import logging
import os

import numpy as np
import joblib

from .. import util
from . import util as dsutil


BASE_URL = "https://github.com/cesium-ml/cesium-data/raw/main/andrzejak/"
ZIP_FILES = ["Z.zip", "O.zip", "N.zip", "F.zip", "S.zip"]
MD5SUMS = {
    "Z.zip": "ca5c761d62704c4d2465822e2131f868",
    "O.zip": "666ade7e9d519935103404d4a8d81d7d",
    "N.zip": "0bb8e39ae7530ba17f55b5b4f14e6a02",
    "F.zip": "10f78c004122c609e8eef74de8790af3",
    "S.zip": "1d560ac1e03a5c19bb7f336e270ff286",
}
CACHE_NAME = "andrzejak.pkl"
ARCHIVE_NAME = "andrzejak.tar.gz"
T_MAX = 23.6

logger = logging.getLogger(__name__)


def download_andrzejak(data_dir):
    """Download sample EEG data.

    Three files are created within `data_dir`:
        - andrzejak.tar.gz (containing .dat files for each time series)
        - andrzejak.csv (header file containing class labels)
        - andrzejak.pkl (cached data for faster loading from disk)

    Parameters
    ----------
    data_dir : str
        Path where downloaded data should be stored.

    Returns
    -------
    dict
        Dictionary with attributes:
            - times: list of (4096,) arrays of time values
            - measurements: list of (4096,) arrays of measurement values
            - classes: array of class labels for each time series
            - archive: path to data archive
            - header: path to header file
    """
    import urllib.request
    import zipfile
    import tarfile
    import hashlib
    
    # Create data directory if it doesn't exist
    os.makedirs(data_dir, exist_ok=True)
    
    # Download and extract ZIP files
    zip_paths = {}
    for zip_file in ZIP_FILES:
        zip_path = os.path.join(data_dir, zip_file)
        zip_paths[zip_file] = zip_path
        
        # Download if not exists or verify existing
        if not os.path.exists(zip_path):
            url = BASE_URL + zip_file
            logger.info(f"Downloading {url}")
            urllib.request.urlretrieve(url, zip_path)
        
        # Verify MD5
        with open(zip_path, 'rb') as f:
            md5_hash = hashlib.md5(f.read()).hexdigest()
        if md5_hash != MD5SUMS[zip_file]:
            raise ValueError(f"MD5 mismatch for {zip_file}: expected {MD5SUMS[zip_file]}, got {md5_hash}")
        
        # Extract ZIP file
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(data_dir)
    
    # Collect all .dat files and their classes
    dat_files = []
    classes = []
    for zip_file, class_label in zip(ZIP_FILES, ['Z', 'O', 'N', 'F', 'S']):
        zip_base = zip_file.replace('.zip', '')
        for i in range(1, 101):  # 100 files per class
            dat_file = f"{zip_base}{i}.dat"
            dat_path = os.path.join(data_dir, dat_file)
            if os.path.exists(dat_path):
                dat_files.append(dat_path)
                classes.append(class_label)
    
    # Create tar.gz archive
    archive_path = os.path.join(data_dir, ARCHIVE_NAME)
    with tarfile.open(archive_path, 'w:gz') as tar:
        for dat_file in dat_files:
            tar.add(dat_file, arcname=os.path.basename(dat_file))
    
    # Create CSV header file
    header_path = os.path.join(data_dir, "andrzejak.csv")
    with open(header_path, 'w') as f:
        for class_label in classes:
            f.write(class_label + '\n')
    
    # Load data into arrays
    times = []
    measurements = []
    for dat_path in dat_files:
        data = np.loadtxt(dat_path)
        measurements.append(data)
        times.append(np.linspace(0, T_MAX, len(data)))
    
    classes = np.array(classes)
    
    # Create pickle cache
    data = {
        'times': times,
        'measurements': measurements,
        'classes': classes,
        'archive': archive_path,
        'header': header_path
    }
    cache_path = os.path.join(data_dir, CACHE_NAME)
    joblib.dump(data, cache_path)
    
    return data


def fetch_andrzejak(data_dir=None):
    """Download (if not already downloaded) and load an example EEG dataset.

    Parameters
    ----------
    data_dir : str, optional
        Path where downloaded data should be stored. Defaults to a subdirectory
        `datasets/andrzejak` within `dsutil.DATA_PATH`.

    Returns
    -------
    dict
        Dictionary with attributes:
            - times: list of (4096,) arrays of time values
            - measurements: list of (4096,) arrays of measurement values
            - classes: array of class labels for each time series
            - archive: path to data archive
            - header: path to header file

    References
    ----------
    Andrzejak, Ralph G., et al. "Indications of nonlinear deterministic and
    finite-dimensional structures in time series of brain electrical activity:
    Dependence on recording region and brain state." *Phys. Rev. E* 64.6
    (2001): 061907.
    """

    if data_dir is None:
        data_dir = os.path.join(dsutil.DATA_PATH, "datasets/andrzejak")
    cache_path = os.path.join(data_dir, CACHE_NAME)

    try:
        data = joblib.load(cache_path)
        logger.warning("Loaded data from cached archive.")
    except (OSError, ValueError):  # missing or incompatible cache
        data = download_andrzejak(data_dir)
    return data
