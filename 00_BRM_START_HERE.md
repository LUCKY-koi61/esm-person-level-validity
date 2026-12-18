# Experience sampling schedules and emotional inertia

Use **[BRM_Review_Archive.zip](BRM_Review_Archive.zip)** for the 18 December 2026 analysis snapshot. [ARCHIVE.sha256](ARCHIVE.sha256) gives its SHA-256 checksum. The other files inherited from the main branch document an earlier analysis. Do not mix them with this snapshot.

Download the ZIP and checksum into a new folder, then run the following commands on macOS. On Linux, use sha256sum in place of shasum -a 256.

~~~sh
shasum -a 256 -c ARCHIVE.sha256
unzip BRM_Review_Archive.zip -d inertia
cd inertia
shasum -a 256 -c SHA256SUMS
~~~

Follow README.md **inside the extracted folder** to set up Python 3.12 and the C++17 compiler. Run the synthetic example with bash reproduce.sh demo. For the empirical work, see OPENESM_INPUTS.md for versioned links and license terms. The input files are hosted by openESM on Zenodo and are excluded from this archive.

Two separate runs, bash reproduce.sh full and bash stress/reproduce.sh full, cover 51 principal and 11 additional machine-readable outputs. In the reference environment the rebuilt files and both PNGs matched the stored versions byte for byte. Other environments may require numerical tolerance. The controls include documented numerical failures and should be interpreted together with the notes in stress/README.md.
