# Data sample

30 images (15 daytime, 15 night) with their YOLO label files, drawn at random (seed 42) from the **test split**
of BDD100K. `sample_list.csv` gives the time of day, weather and scene of each image.

The full dataset (100K images, about 8 GB) is not stored in the repository. Source: BDD100K, Berkeley DeepDrive,
https://bdd-data.berkeley.edu, used for research under the dataset's own licence. To get the data run
`scripts/download_bdd100k.ps1`, then follow the README section "Setup".

Label format: one line per object, `class x_centre y_centre width height` (all relative to the image size);
classes 0 person, 1 car, 2 truck, 3 traffic light.
