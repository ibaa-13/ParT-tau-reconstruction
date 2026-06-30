import torch
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.patches as patches
from tautransformer.dataTransformers import Transform, StandardTransform, HDF5MapDataset
from tautransformer.generalTools import compute_mask
from tautransformer.ParticleTransformer import ParticleTransformer
import numpy as np


def roc_plot(model, test_ds, batch_size, transformers:list[Transform]|None=None):
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    if transformers is None:
        transformers = []
    model.eval()
    y_true = []
    y_score = []

    with torch.no_grad():
        for val_data in tqdm(test_loader, desc=f"Testing"):
            pf_features, pw_features, labels = val_data
            mask = compute_mask(pw_features)
            for transformer in transformers:
                pf_features, pw_features, labels = transformer(pf_features, pw_features, labels)
            logits = model(x=pf_features, v=pw_features, mask=mask)
            probs = torch.softmax(logits, dim=1)[:,1]  # probability for class=1
            y_true.extend(labels.cpu().numpy())
            y_score.extend(probs.cpu().numpy())

    # Compute ROC
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = roc_auc_score(y_true, y_score)

    # Main plot
    fig, ax = plt.subplots(figsize=(7,6), constrained_layout=True)
    ax.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.6f})')
    ax.plot([0, 1], [0, 1], 'k--', label='Random guess')

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve on Test Set")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.7)

    # Define zoom region
    x1, x2 = 0.0, 0.03
    y1, y2 = 0.95, 1.0

    axinscolor = '#FF6F61'
    # Add smaller zoomed inset, shifted to the right and down
    axins = inset_axes(ax, width="25%", height="25%", loc='upper left',
                   bbox_to_anchor=(0.18,-0.12,1,1), bbox_transform=ax.transAxes)
    axins.plot(fpr, tpr)
    axins.plot([0, 1], [0, 1], 'k--')
    axins.set_xlim(x1, x2)
    axins.set_ylim(y1, y2)
    for spine in axins.spines.values():
        spine.set_color(axinscolor)
    axins.grid(True, linestyle="--", alpha=0.5)

    # Add rectangle on main plot to highlight zoomed area
    rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                             linewidth=1, edgecolor=axinscolor, linestyle="-", facecolor="none")
    ax.add_patch(rect)

    plt.savefig("roc_curve.png", dpi=300)
    plt.close()

    print(f"ROC AUC on test set: {roc_auc:.6f}")

if __name__ == '__main__':

    BATCH_SIZE = 400
    MODEL_PATH = ''
    DATA_PATH = '' #.h5 file with all the processed data

    in_memory=True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ParT = ParticleTransformer(input_dim=17, num_classes=2, pair_input_dim=4)
    state_dict = torch.load(MODEL_PATH, map_location=device) 
    ParT.load_state_dict(state_dict)
    ParT = ParT.to(device)

    loaded = np.loadtxt("./means.csv", delimiter=",")
    means = torch.tensor(loaded[0],device=device)
    stds = torch.tensor(loaded[1],device=device)
    stdtransform = StandardTransform(
        add_by=-means,
        multiply_by=stds**(-1))
    
    print(f"Loading dataset in {DATA_PATH}")
    ds = HDF5MapDataset(DATA_PATH, in_memory=in_memory, device=device)

    ds_split = torch.utils.data.random_split(ds, [.80,.10, .10], generator=torch.Generator().manual_seed(42))
    _,_,test_ds = ds_split
    roc_plot(ParT,test_ds, BATCH_SIZE,transformers=[stdtransform])