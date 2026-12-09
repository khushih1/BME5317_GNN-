"""
Builds the functional-network graph used by the functional GNN.

The nodes are still the 19 scalp electrodes. The Yeo-7 networks (Yeo et al., 2011) only
decide which electrodes are linked.

Steps:
  1. Electrode position on the cortex. The positions are the mean MNI coordinates measured
     by Scrivener and Reader (2022, Table 1) in 20 people wearing a standard cap during
     simultaneous EEG-fMRI. Each position is moved to the nearest labelled voxel of the atlas.
  2. Network membership. All labelled cortical voxels within 15 mm of the position are
     counted. The share of voxels in each of the 7 networks gives a membership vector that
     sums to 1. A radius of 15 mm approximates the patch of cortex a scalp electrode records.
  3. Graph. Each electrode is assigned to the network with the largest share. Every pair of
     electrodes in the same network is linked with weight 1, and each electrode keeps a
     self-loop. This gives 34 edges over 5 networks; no electrode is dominated by the limbic
     or ventral attention network.

Atlas: Yeo2011_7Networks_N1000.split_components.FSL_MNI152_1mm.nii.gz and
7Networks_ColorLUT_freeview.txt from github.com/ThomasYeoLab/CBIG
(stable_projects/brain_parcellation/Yeo2011_fcMRI_clustering/1000subjects_reference/
Yeo_JNeurophysiol11_SplitLabels/MNI152/). Save both in data_cache/yeo_2011/.

Run from the repository root:
    python codes/brain_network/build_functional_graph.py
Output (in codes/brain_network/):
    yeo7_membership_r15.csv   membership of each electrode in each network
    adj_yeo7_hard.pkl         the graph, in the same format as Tang's distance graph
"""
import csv
import os
import pickle
import re

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(HERE))
ATLAS_DIR = os.path.join(PROJECT_DIR, 'data_cache', 'yeo_2011')
ATLAS = os.path.join(ATLAS_DIR, 'Yeo2011_7Networks_N1000.split_components.FSL_MNI152_1mm.nii.gz')
ATLAS_LUT = os.path.join(ATLAS_DIR, '7Networks_ColorLUT_freeview.txt')
RADIUS = 15  # mm

# Electrode order used by the data loader (INCLUDED_CHANNELS in tang_dataloader.py)
CHANNELS = ['EEG FP1', 'EEG FP2', 'EEG F3', 'EEG F4', 'EEG C3', 'EEG C4', 'EEG P3', 'EEG P4', 'EEG O1',
            'EEG O2', 'EEG F7', 'EEG F8', 'EEG T3', 'EEG T4', 'EEG T5', 'EEG T6', 'EEG FZ', 'EEG CZ', 'EEG PZ']
ELECTRODES = ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8', 'T3', 'T4', 'T5', 'T6',
              'Fz', 'Cz', 'Pz']
NETWORKS = ['Visual', 'Somatomotor', 'Dorsal Attention', 'Salience / Ventral Attention', 'Limbic', 'Control',
            'Default']
NET_TOKENS = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']  # names in the atlas file

# Cortical position of each electrode, mean MNI coordinates in mm (Scrivener and Reader, 2022, Table 1).
# The 10-10 names T7, T8, P7 and P8 are T3, T4, T5 and T6 here.
CORTEX_MNI = {
    'Fp1': (-24.54, 66.41, 11.97), 'Fp2': (25.25, 66.62, 12.19), 'F7': (-56.68, 30.50, 4.33),
    'F3': (-38.23, 34.47, 46.92), 'Fz': (0.88, 34.43, 62.21), 'F4': (38.59, 34.99, 48.23),
    'F8': (59.39, 27.37, 6.97), 'T3': (-69.72, -20.31, 0.55), 'C3': (-50.88, -21.18, 59.95),
    'Cz': (-0.47, -24.64, 80.16), 'C4': (50.78, -23.18, 63.58), 'T4': (71.04, -23.53, 3.60),
    'T5': (-59.17, -69.14, 0.70), 'P3': (-42.75, -69.51, 49.82), 'Pz': (-1.94, -69.12, 66.04),
    'P4': (39.28, -70.63, 52.38), 'T6': (57.52, -70.05, 4.98), 'O1': (-27.11, -99.78, 6.68),
    'O2': (22.51, -100.07, 8.94),
}


def network_voxels():
    """Coordinates (mm) of every labelled cortical voxel, and its network (1 to 7)."""
    img = nib.load(ATLAS)
    labels = np.asanyarray(img.dataobj).squeeze().astype(int)
    # The atlas splits each network into several pieces; map every piece back to its network.
    piece_to_net = {}
    for line in open(ATLAS_LUT):
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) > 0:
            name = re.match(r'7Networks_[LR]H_([A-Za-z]+)', parts[1]).group(1)
            piece_to_net[int(parts[0])] = NET_TOKENS.index(name) + 1
    net = np.zeros_like(labels)
    for piece, n in piece_to_net.items():
        net[labels == piece] = n
    ijk = np.argwhere(net > 0)
    return nib.affines.apply_affine(img.affine, ijk), net[tuple(ijk.T)]


def membership(xyz, voxel_net):
    """Share of each network among the cortical voxels within RADIUS of each electrode."""
    tree = cKDTree(xyz)
    measured = np.array([CORTEX_MNI[e] for e in ELECTRODES])
    anchors = xyz[tree.query(measured)[1]]  # nearest labelled voxel to each measured position
    out = np.zeros((len(ELECTRODES), len(NETWORKS)))
    for i, a in enumerate(anchors):
        counts = np.bincount(voxel_net[tree.query_ball_point(a, RADIUS)], minlength=len(NETWORKS) + 1)[1:]
        out[i] = counts / counts.sum()
    return out


def hard_graph(member):
    """Link every pair of electrodes whose largest network is the same (weight 1, self-loops 1)."""
    main_net = member.argmax(1)
    return (main_net[:, None] == main_net[None]).astype(np.float32)


def main():
    xyz, voxel_net = network_voxels()
    member = membership(xyz, voxel_net)

    with open(os.path.join(HERE, f'yeo7_membership_r{RADIUS}.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['electrode'] + NETWORKS + ['dominant'])
        for e, row in zip(ELECTRODES, member):
            w.writerow([e] + [round(float(v), 4) for v in row] + [NETWORKS[int(row.argmax())]])

    adj = hard_graph(member)
    with open(os.path.join(HERE, 'adj_yeo7_hard.pkl'), 'wb') as fh:  # same format as Tang's adj_mx_3d.pkl
        pickle.dump([CHANNELS, {c: i for i, c in enumerate(CHANNELS)}, adj], fh)

    n_edges = int((adj.sum() - len(adj)) / 2)
    print(f'{n_edges} edges')
    for k, name in enumerate(NETWORKS):
        members = [e for e, row in zip(ELECTRODES, member) if row.argmax() == k]
        if members:
            print(f'  {name}: {", ".join(members)}')


if __name__ == '__main__':
    main()
