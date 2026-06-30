import sys
import os
from pyLCIO import IOIMPL
from tautransformer.jets import getFilteredJets, jetProcessing
from tautransformer.truthTools import getHadronicTaus, getTrueJets #,getQuarks
import h5py, numpy as np

MAX_PARTICLES = 16

def main():
    if len(sys.argv) != 4:
        print("Usage: python mycode.py <input> <output> <pdg of jet>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_file = sys.argv[2]

    try:
        pdg = int(sys.argv[3])
        if pdg == 15:
            eventtype = 1
            print("Detected signal file")
        else:
            eventtype = 0
            print("Detected background file")
    except ValueError:
        print(f"Error: eventtype must be an integer, got {sys.argv[1]!r}")
        sys.exit(1)

    if not os.path.exists(input_path):
            print(f"Error: Input path '{input_path}' does not exist.")
            sys.exit(1)

    reader = IOIMPL.LCFactory.getInstance().createLCReader()
    reader.open(input_path)
    

    print("Processing data file " + input_path)
    pf_features_list = []
    pw_features_list = []

    nfailed_events = 0
    for k,event in enumerate(reader):
        try:
            if eventtype == 1:
                particles = getHadronicTaus(event)
            else:
                # particles=getQuarks(event)
                particles = getTrueJets(event,pdg) #We map to true jets instead of quarks to be more precise
        except Exception as e:
            print(f"Skipping event number {k+1} due to error getting particles: {e}")
            nfailed_events +=1
            continue

        for jet in getFilteredJets(event.getCollection("JetOut"), particles=particles):
            pf, pw = jetProcessing(jet, n_particles=MAX_PARTICLES)
            pf_features_list.append(pf)
            pw_features_list.append(pw)
            # labels_list.append(1)

    pf_features = np.array(pf_features_list)
    pw_features = np.array(pw_features_list)
    labels = np.full(len(pf_features), eventtype, dtype=np.uint8)
    # labels = np.array(labels_list, dtype=np.uint8)

    print(f"In total {nfailed_events} events failed, which accounts for {nfailed_events/k} events")
    print("Creating file for storage...")
    with h5py.File(output_file, 'w') as h5f:
        for key, arr in [
            ('pf_features', pf_features),
            ('pw_features', pw_features),
            ('labels', labels)
        ]:
            h5f.create_dataset(key, data=arr)

if __name__ == '__main__':
    main()
    print("Process ended successfully.")