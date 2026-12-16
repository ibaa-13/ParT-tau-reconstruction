# from .generalTools import getFourMomentum,dotm
from collections import Counter
import numpy as np


def distJet2Particles(jet,particles:list)->list:
    jet_theta = jet.getLorentzVec().Theta()
    jet_phi = jet.getLorentzVec().Phi()

    distances = []
    for p in particles:
        tau_theta = p.getLorentzVec().Theta()
        tau_phi = p.getLorentzVec().Phi()
        distances.append(np.hypot(tau_theta-jet_theta,tau_phi-jet_phi))
    return distances

def isTauJet(jet,hadronic_taus:list,threshold:float = 0.4)->bool:
    distances = np.array(distJet2Particles(jet,hadronic_taus))
    return np.any(distances < threshold)

def getFilteredJets(jets:list,min_pt:float=5.,particles:list|None=None,max_distance:float=0.4,getindices:bool=False):
    jetsFinal = []
    indices = []

    for k,jet in enumerate(jets):
        theta = jet.getLorentzVec().Theta() * 180./np.pi
        pt = jet.getLorentzVec().Pt()
        if not (theta>10 and theta < 170 and pt > min_pt): #and len(jet.getParticles())<16:
            continue #If the jet does not verify these conditions we stop considering it
        
        if particles is not None:
            # Now we try to map a jet to a particle
            distances=distJet2Particles(jet,particles)
            if all(d > max_distance for d in distances):
                continue

        jetsFinal.append(jet)
        indices.append(k)

    if getindices: 
        return jetsFinal,indices
    return jetsFinal

def jetProcessing(jet,n_particles=16):
    
    result = np.zeros((n_particles, 17))
    result2 = np.zeros((n_particles, 4))

    pfos = jet.getParticles()
    n = len(pfos)
    if n>n_particles: 
        pfos = sorted(pfos, key = lambda pfo: pfo.getLorentzVec().Pt(), reverse=True)
        pfos = pfos[:n_particles]

    for i, particle in enumerate(pfos):
        momentum = particle.getLorentzVec()
        pt1 = momentum.Pt()
        if pt1<1e-3:
            continue
        energy = momentum.E()
        diffeta = momentum.Eta() - jet.getLorentzVec().Eta()
        diffphi = momentum.Phi() - jet.getLorentzVec().Phi()
        result[i,0] = diffeta
        result[i,1] = diffphi
        result[i,2] = np.log(pt1)
        result[i,3] = np.log(energy)
        result[i,4] = np.log(pt1/jet.getLorentzVec().Pt())
        result[i,5] = np.log(energy/jet.getEnergy())
        result[i,6] = np.sqrt(diffeta**2+diffphi**2)
        result[i,7] = particle.getCharge()
        pid = abs(particle.getType())
        result[i,8] = pid == 11
        result[i,9] = pid == 13
        result[i,10] = pid == 22
        result[i,11] = pid in [211,321,2212]
        result[i,12] = pid in [130,2112,0]

        tracks = particle.getTracks()
        if tracks:
            track = tracks[0]  # take the first track (main track)

            d0 = np.tanh(track.getD0())       # transverse impact parameter
            z0 = np.tanh(track.getZ0())      # longitudinal impact parameter
            sig_d0 = track.getCovMatrix()[0]**0.5  # sqrt of variance element
            sig_z0 = track.getCovMatrix()[9]**0.5

            # clamp to a reasonable range
            sig_d0 = np.clip(sig_d0, 1e-6, 100.0)
            sig_z0 = np.clip(sig_z0, 1e-6, 100.0)

            result[i,13:17] = [d0,z0,sig_d0,sig_z0]
        
        #Pairwise features

        result2[i,0] = momentum.X()
        result2[i,1] = momentum.Y()
        result2[i,2] = momentum.Z()
        result2[i,3] = energy
        # for j in range(i, n):  # start from i to avoid duplicate work
        #     p2 = pfos[j]
        #     pt2 = p2.getLorentzVec().Pt()

        #     delta = np.hypot(particle.getLorentzVec().Eta() - p2.getLorentzVec().Eta(),
        #                     particle.getLorentzVec().Phi() - p2.getLorentzVec().Phi())
        #     minpt = min(pt1, pt2)

        #     kt = minpt * delta
        #     z = minpt / (pt1 + pt2)
        #     totalmomentum = getFourMomentum(particle) + getFourMomentum(p2)
        #     msquared = dotm(totalmomentum, totalmomentum)

        #     # Fill upper triangle
        #     result2[i, j, 0] = delta
        #     result2[i, j, 1] = kt
        #     result2[i, j, 2] = z
        #     result2[i, j, 3] = msquared

        #     # Mirror to lower triangle
        #     if i != j:
        #         result2[j, i, 0] = delta
        #         result2[j, i, 1] = kt
        #         result2[j, i, 2] = z
        #         result2[j, i, 3] = msquared
        
    return result.T,result2.T

def checkJetParticles(jets):

    for i, jet in enumerate(jets):
        print(f"\n=== Jet {i} ===")

        pfos = jet.getParticles()
        pid_counter = Counter()

        for pfo in pfos:
            pdg = pfo.getType()
            pid_counter[pdg] += 1

        if pid_counter:
            print("Reconstructed PDG distribution in this jet:")
            for pdg, count in pid_counter.items():
                print(f"  PDG: {pdg}, Count: {count}")
        else:
            print("No PFOs in this jet.")