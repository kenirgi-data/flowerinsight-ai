# Dataset — Oxford Flowers 102

## Official source

Oxford Flowers 102 is provided by the Visual Geometry Group (VGG), University of Oxford.

Official page: https://www.robots.ox.ac.uk/~vgg/data/flowers/102/

## Required files

Download these files from the official page:

1. `102flowers.tgz` — flower image archive.
2. `imagelabels.mat` — image class labels.
3. `setid.mat` — official training, validation, and test split identifiers.

Direct links:

- https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz
- https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat
- https://www.robots.ox.ac.uk/~vgg/data/flowers/102/setid.mat

## Dataset facts

- Number of categories: 102.
- Total images: 8,189.
- The official page describes between 40 and 258 images per category.
- The labels and split identifiers are supplied separately as MATLAB `.mat` files.

## Suggested local layout

Keep downloaded data out of Git commits. A local working layout can be:

```text
dataset/
├── README.md
└── OxfordFlowers102/
    ├── jpg/
    ├── imagelabels.mat
    └── setid.mat
```

The exact extracted folder layout may vary; inspect the archive before configuring notebook paths.

## Important experimental notes

- Verify image count, label count, class distribution, and image readability before training.
- Confirm how the supplied split identifiers map to the images before using them.
- Do not assume that the official split has a conventional 70/15/15 ratio.
- If creating a new split, document the method and use the same split for both models.
- Apply random data augmentation only to training data, not validation or test data.
- Avoid placing duplicate or near-duplicate images across training, validation, and test partitions.

## Citation and usage

Credit the Oxford Flowers 102 dataset and link to its official page in project reports and documentation. Review the official README and terms on the dataset website before redistribution or publication.
