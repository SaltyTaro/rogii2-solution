#!/usr/bin/env bash
# CPU, ~1.5 h. Competition files in /data/rogii (unpacked, original names) -> training inputs.
source ~/rogii/run/env.sh
for f in metric.py sample_submission.csv train_manifest.csv train_curves_b12.csv; do have $ROGII_DATA/$f || { echo "missing $f"; exit 1; }; done
mkdir -p $KIN/{test,b12full,weights} $K/rogii-unet $A $E $S $ROGII_DATA/rounds/x9_all415 $FULL_ROOT/rounds/x9_all415
keep run/splits/lockbox-v4-pool*.txt $ROGII_DATA/rounds; keep run/splits/wells.csv $ROGII_DATA/rounds/x9_all415
keep run/splits/lockbox-v4-pool*.txt $FULL_ROOT/rounds; keep run/splits/wells.csv $FULL_ROOT/rounds/x9_all415
keep run/splits/sel_drop.txt $FULL_ROOT
have $ROGII_DATA/test_modes.csv || python run/test_modes.py
python prep/kaggle_datasets.py crop            # train images / masks cropped to the annotated zone + 64 px, lossless
python prep/count_masks.py build               # curves per pixel, from the annotation
for d in test_images_01 test_images_02 sample_submission.csv metric.py train_manifest.csv; do ln -sfn $ROGII_DATA/$d $KIN/test/$d; done
if ! have $KIN/b12full/b12full_1.tar; then     # the uncut scans of batch 12
  cd $ROGII_DATA/train_images_b12 && ls | sort > /tmp/b12 && split -n l/2 -d /tmp/b12 /tmp/b12_
  tar -cf $KIN/b12full/b12full_0.tar -T /tmp/b12_00 && tar -cf $KIN/b12full/b12full_1.tar -T /tmp/b12_01
fi
