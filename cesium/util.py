import contextlib
import errno
import os
import sys
import tarfile
import tempfile
import zipfile


__all__ = ["shorten_fname", "remove_files", "extract_time_series"]


def shorten_fname(file_path):
    """Extract the name of a file (omitting directory names and extensions).

    Parameters
    ----------
    file_path : str
        Absolute or relative path to a file.

    Returns
    -------
    str
       The name of the file with directory names and extensions removed.

    """
    return os.path.splitext(os.path.basename(file_path))[0]


def remove_files(paths):
    """Remove specified file(s) from disk.

    Parameters
    ----------
    paths : str or list of str
        Path(s) to file(s) to be removed from disk.

    """
    if isinstance(paths, str):
        paths = [paths]

    for path in paths:
        try:
            os.remove(path)
        except OSError as e:
            if e.errno != errno.ENOENT:
                raise
            else:
                pass


@contextlib.contextmanager
@contextlib.contextmanager
def extract_time_series(data_path, cleanup_archive=True, cleanup_files=False, extract_dir=None):
    """Extract zip- or tarfile of time series file and return file paths.

    If the given file is not a tar- or zipfile then it is treated as a single
    time series filepath.

    Parameters
    ----------
    data_path : str
        Path to data archive or single data file.

    cleanup_archive : bool, optional
        Boolean specifying whether to delete the original archive (if
        applicable). Defaults to True.

    cleanup_files : bool, optional
        Boolean specifying whether to delete the extracted files when exiting
        the given context. Defaults to False.

    extract_dir : str, optional
        Directory into which files are to be extracted (if applicable). If
        None, a temporary directory is created.

    Yields
    ------
    list of str
        List of full paths to time series files.
    """
    # Determine if it's a zip or tar file
    is_zip = zipfile.is_zipfile(data_path)
    is_tar = tarfile.is_tarfile(data_path)
    
    # Handle archive extraction
    if is_zip or is_tar:
        # Use provided extract_dir or create temporary directory
        if extract_dir is None:
            extract_dir = tempfile.mkdtemp()
        
        # Extract based on file type
        if is_zip:
            with zipfile.ZipFile(data_path, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
        else:
            with tarfile.open(data_path, 'r:*') as tar_ref:
                tar_ref.extractall(extract_dir)
        
        # Collect extracted file paths
        extracted_files = []
        for root, dirs, files in os.walk(extract_dir):
            for file in files:
                extracted_files.append(os.path.join(root, file))
        
        # Clean up archive if requested
        if cleanup_archive:
            remove_files(data_path)
        
        yield extracted_files
        
        # Clean up extracted files if requested
        if cleanup_files:
            remove_files(extracted_files)
    else:
        # Not an archive, treat as single file
        yield [data_path]
