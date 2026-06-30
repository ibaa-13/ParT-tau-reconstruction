from collections import Counter

MCP_POSITIONS = {
    "TAU1" : 8,
    "TAU2" : 9,
    "HIGGS" : 10
}

class ParticleSelectionError(Exception):
    """Raised when a particle selection is invalid."""
    pass


def check_particles(particles, expected_pdg, expected_count=None, particle_name="particle"):
    """
    Validate a list (or single) particle selection.

    Args:
        particles (list or object): List of particle objects, or a single particle.
        expected_pdg (int or list[int]): PDG ID(s) expected for the particles.
        expected_count (int, optional): Expected number of particles. If None, no count check.
        particle_name (str): Name for error messages (e.g., 'tau', 'electron').

    Raises:
        ParticleSelectionError: If count or PDG check fails.

    Returns:
        bool: True if the selection passes all checks.
    """
    # If a single particle is given, wrap it in a list
    if not isinstance(particles, (list, tuple)):
        particles = [particles]

    # Normalize expected_pdg to a list
    if isinstance(expected_pdg, int):
        expected_pdg = [expected_pdg]

    # Check count
    if expected_count is not None and len(particles) != expected_count:
        raise ParticleSelectionError(
            f"Expected {expected_count} {particle_name}(s), but got {len(particles)}."
        )

    # Check PDG IDs
    invalid = [p.getPDG() for p in particles if abs(p.getPDG()) not in expected_pdg]
    if invalid:
        raise ParticleSelectionError(
            f"Invalid PDG IDs found for {particle_name}(s): {invalid}. "
            f"Expected PDG IDs: {expected_pdg}."
        )

    return True


def getTauDaughters(taus:list,keepPhotons:bool=False):
    """Takes the first two independent taus and return all the final decay PIDs

    Args:
        taus (list): taus whose decay we want to check
        keepPhotons (bool): whether or not to keep the photons

    Returns:
        list: PID of the final daughters
    """

    check_particles(taus, expected_pdg=15, expected_count=2, particle_name="tau")


    def getIndependentTaus(taus):
        """
        Input: list of two tau particles (MCParticle objects)
        Output: list of the deepest tau in each decay chain
        """

        def find_last_tau(particle, branch_index=0):
            # Get all tau daughters among the current particle's daughters
            tau_daughters = [d for d in particle.getDaughters() if abs(d.getPDG()) == 15]
            
            if tau_daughters:
                # If there are tau daughters, pick the correct branch and go deeper
                idx = branch_index if branch_index < len(tau_daughters) else 0
                return find_last_tau(tau_daughters[idx], branch_index)
            
            # If no tau daughters, check other daughters (like 94) for more taus
            other_daughters = particle.getDaughters()
            for d in other_daughters:
                if abs(d.getPDG()) != 15:
                    # Explore non-tau daughters recursively
                    candidate = find_last_tau(d, branch_index)
                    if candidate is not None:
                        return candidate
            
            # If nothing else found and this particle is a tau, return it
            return particle if abs(particle.getPDG()) == 15 else None

        return [
            find_last_tau(taus[0], branch_index=0),
            find_last_tau(taus[1], branch_index=1)
        ]

    independetTaus = getIndependentTaus(taus)
    return [getLastDaughters(tau,keepPhotons) for tau in independetTaus]

def getLastDaughters(particle, keepPhotons:bool, found = None): # Gets last daughters in the whole chain for a given particle recursively
    if found is None:
        found = []
        
    daughters = particle.getDaughters()
    if daughters.size() == 0 or all(abs(d.getPDG()) == 22 for d in daughters) or isRarePionDecay(particle): # This is a test on whether we add it or we keep looking in the daughters
        pdg = particle.getPDG()
        if keepPhotons or pdg != 22: # Check whether to keep photons
            found.append(pdg)
    else:
        for d in daughters:
            getLastDaughters(d,keepPhotons,found) #Keep checking through daughters
    return found

def hasPDGDaugther(particle, PDGlist:list[int]): # Checks whether the particle has an given immediate daughter
    return any(abs(d.getPDG()) in PDGlist for d in particle.getDaughters())

def isRarePionDecay(particle): #Check whether the hadrons decay in something weird
    pdg = abs(particle.getPDG())
    if pdg in [111,211,321]:
        if hasPDGDaugther(particle,[11,13,2212,2112]):
            return True
    return False

def isHadronic(decay:list[int]):
        if any(x in [abs(d) for d in decay] for x in [111,211, 321]):
            return True
        else:
            return False
        
def getHiggsDecay(event): #Looks for the higgs decay in the decay chain
    mcps = event.getCollection("MCParticlesSkimmed")
    Higgs = mcps.getElementAt(MCP_POSITIONS["HIGGS"])
    daughters = Higgs.getDaughters()
    # assert abs(Higgs.getPDG()) == 25
    check_particles(Higgs, expected_pdg=25, expected_count=1, particle_name="Higgs")
    return daughters

def getHadronicTaus(event,higgsTaus:bool = False):
    mcps = event.getCollection('MCParticlesSkimmed')
    tau1 = mcps.getElementAt(MCP_POSITIONS["TAU1"])
    tau2 = mcps.getElementAt(MCP_POSITIONS["TAU2"])
    taus = [tau1,tau2]
    final_state = getTauDaughters(taus,False)

    if higgsTaus:
        daughters = getHiggsDecay(event)
        daughters = [d for d in daughters if abs(d.getPDG())==15]
        if daughters:
            final_state.extend(getTauDaughters(daughters,False))
            taus.extend(daughters)

    hadronic_taus = [taus[i] for i in range(len(taus)) if isHadronic(final_state[i])]
    return hadronic_taus

def classify_tau_decays(decay_pair):
    """
    Classify tau decays.

    For each decay (list of PDG IDs), return a tuple:
    - (0, N) for leptonic decays,
    - (1, N) for hadronic decays,
    A -1 means unrecognized.

    Parameters:
        decay_pair (list of list of int): Two tau decays, each a list of PDG IDs.

    Returns:
        tuple: Classification of each decay.
    """
    
    def process_decay(decay:list[int],hadronic:bool): #Returns a tuple ready to be classified
        decay2 = [abs(pid) for pid in decay]
        if hadronic: #Filter Hadronic decays
            decay2 = [x for x in decay2 if x in (211,111,16,321,311)]
        else:
            decay2 = list(set(decay2))
        decay2 = tuple(sorted(decay2))

        if decay2 == (12, 16):
            decay2 = (11, 12, 16)
        if decay2 == (11,14,16):
            decay2 = (13,14,16)

        return decay2

    def classify_single_decay(decay):

        hadronic = isHadronic(decay)
        particles_processed = process_decay(decay,hadronic)
        match particles_processed:
            # Leptonic decays
            case (11, 12, 16):       # e- nu_e nu_tau
                k = 0
            case (13, 14, 16):       # mu- nu_mu nu_tau
                k = 1 

            # Hadronic decays
            case (16, 111, 211):                         # pi- pi0 nu_tau
                k = 0
            case (16, 211):                              # pi- nu_tau
                k = 1
            case (16, 111, 111, 211):                    # pi- 2pi0 nu_tau
                k = 2
            case (16, 211, 211, 211):                    # 3 charged pions nu_tau
                k = 3
            case (16, 111, 211, 211, 211):               # 3 charged pions + pi0 nu_tau
                k = 4
            case (16, 111, 111, 111, 211):               # pi- + 3 pi0 nu_tau
                k = 5
            case (16, 321):                              # K- nu_tau
                k = 6
            case (16, 111, 321):                         # K- pi0 nu_tau
                k = 7
            case (16, 211, 311):                         # pi- K0 nu_tau
                k = 8
            case (16, 111, 111, 211, 211, 211):
                k=9
            case (16, 111, 211, 211, 211, 211, 211):
                k=10
            case _: # Unknown decay
                k = -1
        return (1 if hadronic else 0, k)
    classification = [classify_single_decay(decay) for decay in decay_pair]
    return classification

def getQuarks(event):
    mcps = event.getCollection('MCParticlesSkimmed')

    quarks = []
    for i, p in enumerate(mcps):
        if i >= 100:
            break
        pdg = abs(p.getPDG())
        if pdg in (5, 21):
            quarks.append(p)
    return quarks

def getTrueJets(event, pdg):
    icns = event.getCollection('InitialColourNeutrals')
    
    # see here: https://github.com/iLCSoft/MarlinReco/tree/master/Analysis/TrueJet
    found_trueJets_from_Z = []

    for icn in icns:
        if icn.getParticleIDs()[0].getPDG() == 23: #Z boson
            
            mappedTrueJets = icn.getParticles()
            for trueJet in mappedTrueJets:
                if abs(trueJet.getParticleIDs()[0].getPDG()) == pdg:
                    found_trueJets_from_Z.append(trueJet)
    return found_trueJets_from_Z


def generate_tau_decay_table(reader):
    """
    Reads tau decay events from the input file and generates a LaTeX table
    with decay types, modes, and their percentages.

    Parameters:
        input_file (str): Path to the .slcio input file

    Returns:
        str: LaTeX table code as a string
    """
    
    # -----------------------------
    # 1. Read events and classify tau decays
    # -----------------------------
    
    total_classifications = []
    for event in reader:
        mcps = event.getCollection('MCParticlesSkimmed')
        
        tau1 = mcps.getElementAt(MCP_POSITIONS["TAU1"])
        tau2 = mcps.getElementAt(MCP_POSITIONS['TAU2'])
        
        final_state = getTauDaughters([tau1, tau2], False)
        classified = classify_tau_decays(final_state)
        
        total_classifications.extend(classified)
    
    reader.close()
    
    # -----------------------------
    # 2. Compute counts and percentages
    # -----------------------------
    counts = Counter(total_classifications)
    total_count = sum(counts.values())
    percentages = {key: (value / total_count) * 100 for key, value in counts.items()}
    
    # -----------------------------
    # 3. Define decay map (ordered)
    # -----------------------------
    decay_map = {
        (0, 0): ("Leptonic", r"$e^- \nu_e \nu_\tau$"),
        (0, 1): ("Leptonic", r"$\mu^- \nu_\mu \nu_\tau$"),
        (1, 0): ("Hadronic", r"$\pi^\pm \pi^0 \nu_\tau$"),
        (1, 1): ("Hadronic", r"$\pi^\pm \nu_\tau$"),
        (1, 2): ("Hadronic", r"$\pi^\pm 2\pi^0 \nu_\tau$"),
        (1, 3): ("Hadronic", r"$3\pi^\pm \nu_\tau$"),
        (1, 4): ("Hadronic", r"$3\pi^\pm + \pi^0 \nu_\tau$"),
        (1, 5): ("Hadronic", r"$\pi^\pm + 3\pi^0 \nu_\tau$"),
        (1, 6): ("Hadronic", r"$K^- \nu_\tau$"),
        (1, 7): ("Hadronic", r"$K^- \pi^0 \nu_\tau$"),
        (1, 9): ("Hadronic", r"$\pi^- + \dots $ (5 particles)"),
        (1, 10): ("Hadronic", r"$\pi^- + \dots $ (7 particles)"),
        (1, -1): ("Hadronic", r"Other")
    }
    
    # -----------------------------
    # 4. Build LaTeX table
    # -----------------------------
    latex_table = r"""\begin{table}[H]
\centering
\begin{tabular}{|c|c|c|}
\hline
\textbf{Type} & \textbf{Decay Mode} & \textbf{Percentage (\%)} \\
\hline
"""
    for key in decay_map:
        type_str, mode_str = decay_map[key]
        percent = percentages.get(key, 0.0)  # default 0 if key not found
        latex_table += f"{type_str} & {mode_str} & {percent:.2f} \\\\ \n"
    
    latex_table += r"""\hline
\end{tabular}
\caption{Classification of tau decays with relative fractions.}
\label{tab:tau_decays}
\end{table}"""
    
    return latex_table
    