#!/bin/bash
# Sets up the environment on the cluster (ltb). Run it with
#     source setup.sh
# so that the loaded modules remain available in your shell.
# Loads the modules used in job.sh and downloads the MNIST test data set to
# /work/scratch/kurse/kurs00107/$USER/DNN_data, where DNN_app reads it from.

module load gcc/13.5.0 cmake/4.4

DNN_DATA_DIR="/work/scratch/kurse/kurs00107/$USER/DNN_data"
DNN_DATA_FILE="$DNN_DATA_DIR/mnist_test.csv"
DNN_DATA_URL="https://data.pjreddie.com/files/mnist_test.csv"

if [ -s "$DNN_DATA_FILE" ]; then
    echo "Data set already present: $DNN_DATA_FILE"
else
    mkdir -p "$DNN_DATA_DIR"
    if curl -fL --retry 3 -o "$DNN_DATA_FILE.part" "$DNN_DATA_URL"; then
        mv "$DNN_DATA_FILE.part" "$DNN_DATA_FILE"
        echo "Downloaded data set to $DNN_DATA_FILE"
    else
        rm -f "$DNN_DATA_FILE.part"
        echo "Error: downloading $DNN_DATA_URL failed" >&2
    fi
fi

unset DNN_DATA_DIR DNN_DATA_FILE DNN_DATA_URL
