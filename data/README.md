# Datasets (not committed)

All datasets are public; download them into the layout below (or point the
environment variables at existing copies).

```
data/
├── dronerf/raw/            *.bin recordings  (or set $DRONERF_RAW)
├── cwru/                   *.mat 12 kHz drive-end files
├── har/UCI HAR Dataset/    unzipped UCI HAR archive
└── drilling/               (or set $DRILLING_DATA)
    ├── processed/volve_onbottom.parquet
    └── forge/Well_58-32_raw_pason_log.csv
```

- **DroneRF** — Allahham et al., *Data in Brief* 26:104313, 2019.
  https://doi.org/10.1016/j.dib.2019.104313
- **CWRU bearing data** — Case Western Reserve University Bearing Data Center,
  12 kHz drive-end seeded faults. https://engineering.case.edu/bearingdatacenter
- **UCI HAR** — Anguita et al., ESANN 2013.
  https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
- **Volve** — Equinor open data. https://www.equinor.com/energy/volve-data-sharing
- **Utah FORGE well 58-32** — DOE Geothermal Data Repository. https://gdr.openei.org

The Volve drilling parquet is a preprocessed on-bottom extract; the script
`experiments/run_drilling.py` documents the expected columns.
