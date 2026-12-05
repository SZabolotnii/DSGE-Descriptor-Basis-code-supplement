# Reproduction and scope

Source: Tanja Dorst, Maximilian Gruber and Anupam Prasad Vedurmudi (2021), Sensor data set of one electromechanical cylinder at ZeMA testbed (ZeMA DAQ and Smart-Up Unit), Zenodo, DOI 10.5281/zenodo.5185953, CC BY 4.0. Use axis11_2kHz_ZeMA_PTB_SI.h5. The archived file MD5 in the Zenodo catalogue is f0247ee843b21b233a76440a69b58b24. The experiment read the two complete X-axis slices using ranged retrieval and verified their SHA-256 digests as recorded in results/results.json. The full archive MD5 was not computed.

Using Python 3.12 with NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, pandas and h5py, run:

    python analyze.py axis11_2kHz_ZeMA_PTB_SI.h5 --out replay

The HDF5 arrays in h5py axis order are (3, 1000, 4766). The selected channel is index 0 of PTB_SUU/BMA_280/Acceleration/qudt:value and qudt:standardUncertainty. The indexed waveform matrix has 4,766 rows and no excluded invalid records. Predictions use the first and last quarters only. Acquisition order provides a proxy endpoint for this experiment. No independently diagnosed fault label or reference acceleration waveform is used.

The per-cycle sensitivity CSV contains the number of positive predictions and flips out of 128, the nominal binary logit, and the mean shifts in the own-stage score. The uncertainty model is an ensemble around the measured waveform. The shared scenario has unit correlation in standardized errors and is attenuated by window standardization. Lower and upper reported rates across the three scenarios are not statistical bounds. Reported F1 is pooled over held-out cycles. Use the fold results to see temporal variation. Times and sampled records of this single cylinder cannot establish performance on another asset.
