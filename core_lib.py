"""
    Helper functinos to (possibly...) aid in the assignment. 
    All are actually optional --except-- for when reading the data and mapping files.

    import this script with the code: import A4Helper
        You can then use functions (e.g.,) A4Helper.get_file_as_array(str) by passing the name of the file.
    
    Example:
        A4Helper.get_file_as_array('patients.csv') # Gives back a tuple (header, data)
        
        For this function you may find that you don't actually need the header. 
            It is just there to help understand the data, encase of confusion on what the contents of the array are.
"""

import numpy as np

def get_file_as_array(file_path: str) -> tuple[tuple[str], np.ndarray]:
    """
        Read the given file and return a tuple
            The tuple contains: (the header as a list of strings, and the files contents as a 2D numpy array)

            If  there is no data then a tuple (None, None) is returned instead.
            Expected a code column.

        Params:
            file_path (str): Path or name for the file to be read. 
    """

    DELIM = ','
    ICD_HEADER = 'code'
    header, data = (None, None)
    print(f'A4Helper: reading file {file_path}')
    with open(file_path, 'rt', encoding='utf-8') as f:
        header = f.readline().strip().split(DELIM)

        data = []
        for line in f:
            str_values = line.strip(' \n\r').split(DELIM)
            row = []
            
            for i, val in enumerate(str_values):
                if val.isnumeric() and not header[i].startswith(ICD_HEADER):
                    row.append(int(val))
                else:
                    row.append(val.strip())
                    
            data.append(row)
        data = np.asarray(data, dtype=object)

    print(f'A4Helper: completed parsing. Read {len(data)} rows and {len(header)} columns.')
    return (header, data)

def get_mapping_dict(file_path: str) -> dict[str:str]:
    """
        Read the given mapping file and return a dictionary.
        The file must follow the format x;y for two columns x and y, and must include a header.
        The dictionary has x as the key and y as the value.
            In a mapping file it is expected that x is a code and y is a description of the code.

        Params:
            file_path (str): Path or name for the mapping file.
    """

    DELIM = ';'
    with open(file_path, 'rt', encoding='utf-8') as f:
        next(f)
        return {icd.strip() : long.strip() for icd, long in (line.split(DELIM) for line in f)}
    

def sample_np_arr(data: np.ndarray, k: int) -> np.ndarray | None:
    """
        Accepts a 1D boolean array and an integer k.
        The boolean array (data) is strictly a boolean array.
        The function then returns a sample of k elements from the boolean array.
            The k elements will be the only True values in the returned array. 

            For example:  [true true false] with k = 1 can result in either [true false false] or [false true false].

        If k is larger than the length of the array or less than or equal to zero,
            then an array of all False values is returned (i.e., selection invalid).
            
        Params:
            data (np.ndarray): The 1D boolean array to sample from.
            k (int): The number of elements to sample.
    """

    sample = None
    if data.dtype == bool:
        
        sample = np.full(len(data), False)
        if k <= sum(data) and k > 0:
            true_options = np.flatnonzero(data) 

            choices = np.random.choice(true_options, size=k, replace=False)
            sample[choices] = True
            
        elif sum(data) != 0 and k > 0:
            print('\x1b[31mA4Helper.py (Warning): sample_np_arr may have unexpectedly returned a boolean array of all False values.\x1b[0m')

        if k > sum(data):
            print('\x1b[31mA4Helper.py (Warning): K is too large for this sample.\x1b[0m')
    else:
        print('\x1b[31mA4Helper.py (Warning): Numpy array passed to sample_np_arr is not a boolean array.\x1b[0m')

    return sample


def get_common_dis(data : np.ndarray, k:int = 10) -> tuple[list[str], list[int]]:
    """
        Gather the top k diseases or health related issues recorded in the 2D numpy array of hospital data.
        Return a tuple of two lists: The top x diseases (by ICD code) and their respective counts.

        Assumes the icd code is the 4th column.
    """
    
    ICD_INDEX = 4
    top_x = [0 for _ in range(k)]
    top_x_counts = [0 for _ in range(k)]
    counts = {}
    
    for val in data[:, ICD_INDEX]:
        if val in counts:
            counts[val] += 1
        else:
            counts[val] = 1

    for val in counts:
        i = 0
        inserted = False

        while i < len(top_x) and not inserted:
            if counts[val] > top_x_counts[i]:
                top_x.insert(i, val)
                top_x = top_x[:-1]
                top_x_counts[i] = counts[val]
                inserted = True

            i += 1

    return top_x, top_x_counts