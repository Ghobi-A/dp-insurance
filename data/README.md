# Insurance benchmark data

The copy used in the historical experiments matches byte-for-byte version 1 of [Miri Choi's Medical Cost Personal Datasets on Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance). The listing attributes it to Brett Lantz's *Machine Learning with R* teaching materials and credits the [Stedy mirror](https://github.com/stedy/Machine-Learning-with-R-datasets).

Kaggle labels the database [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and the contents [Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). This repository's MIT code licence does not grant rights over this dataset. The ultimate source and permission chain are unverified. See the [release audit](../docs/DATA_RELEASE_AUDIT.md) before redistribution.

For a local reproduction, obtain the official Kaggle download under its stated terms, extract insurance.csv to this directory and compare its SHA-256 to:

    388eff679557d08ac19f463d025de5e0b4adc482537c8456d19934d78621fd47

Running the working-paper figure verifier requires only committed aggregate inputs.
