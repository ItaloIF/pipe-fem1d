import numpy as np
import random

def sample_fraction(bins, probs):
    idx = np.random.choice(len(bins), p=probs)
    lower = 0.0 if idx == 0 else bins[idx - 1]
    upper = bins[idx]
    return np.random.uniform(lower, upper)

def partition_into_min_groups(n, min_size=3):
    """
    Partition integer n into a list of integers each >= min_size.
    Strategy: start with floor(n/min_size) groups of size min_size, then distribute remainder +1 to groups round-robin.
    """
    k = n // min_size
    # k must be >= 1 because we ensure n >= min_size before calling
    groups = [min_size] * k
    rem = n - k * min_size
    i = 0
    while rem > 0:
        groups[i % k] += 1
        rem -= 1
        i += 1
    return groups

def generate_random_pipeline_config(material_dists, n_segments, check_valid=True):
    mats = list(material_dists.keys())
    m1, m2, m3 = mats[0], mats[1], mats[2]

    # Sample fractions until valid configuration (including n1 >= 3 and totals valid) ---
    valid = False
    while not valid:
        f1 = sample_fraction(material_dists[m1]['bins'], material_dists[m1]['probs'])
        f2 = sample_fraction(material_dists[m2]['bins'], material_dists[m2]['probs'])
        f3 = 1.0 - (f1 + f2)

        if 0.0 <= f3 <= 1.0:
            n1 = int(round(f1 * n_segments))
            n2 = int(round(f2 * n_segments))
            n3 = n_segments - (n1 + n2)

            if n3 < 0:
                reduce_by = min(n2, -n3)
                n2 -= reduce_by
                n3 += reduce_by

            # Ensure n1 >= 3 and totals valid
            if n1 >= 3 and n1 + n2 <= n_segments and n3 >= 0:
                valid = True

    # Create m1 blocks where each block size >= 3 ---
    m1_groups = partition_into_min_groups(n1, min_size=3) if n1 > 0 else []

    blocks = []
    for g in m1_groups:
        blocks.append([m1] * g)
    blocks.extend([[m2]] * n2)
    blocks.extend([[m3]] * n3)

    random.shuffle(blocks)

    sample = []
    for block in blocks:
        sample.extend(block)

    if check_valid:
        assert len(sample) == n_segments, f"Generated length {len(sample)} != {n_segments}"
        i = 0
        while i < len(sample):
            if sample[i] == m1:
                j = i
                while j < len(sample) and sample[j] == m1:
                    j += 1
                run_len = j - i
                assert run_len >= 3, f"Found m1 run of length {run_len} < 3"
                i = j
            else:
                i += 1
                
    return sample

def configurations_to_elements(config, element_length, joint_length):
    elements = []
    for i in range(len(config)):
        mat = config[i]
        elements.append(mat)
        if i < len(config) - 1:
            next_mat = config[i + 1]
            if mat == next_mat:
                joint = 'j' + mat
            else:
                if 'PE' in (mat, next_mat):
                    joint = 'jPE'
                else:
                    joint = 'jOT'
            elements.append(joint)

    # lengts is 5.5m for elements and 0.09m for joints
    lengths = []
    for el in elements:
        if el.startswith('j'):
            lengths.append(joint_length)
        else:
            lengths.append(element_length)

    return elements, lengths

def merge_joints_diffs_to_SS(elements, lengths):
    merged_elements = []
    merged_lengths = []
    extra_length = 0.0
    for i in range(len(elements)):
        el = elements[i]
        length = lengths[i]
        if el in ['SS', 'jSS']:
            merged_elements.append(el)
            merged_lengths.append(length)
            next_el = elements[i + 2] if i + 2 < len(elements) else None
            if next_el in ['PE', 'OT']:
                next_length = lengths[i + 1] if i + 1 < len(lengths) else 0.0
                extra_length = next_length
        elif el in ['PE', 'OT']:
            next_el = elements[i + 2] if i + 2 < len(elements) else None
            if next_el == 'SS':
                next_length = lengths[i + 1] if i + 1 < len(lengths) else 0.0
                merged_elements.append(el)
                merged_lengths.append(length + next_length + extra_length)
                extra_length = 0.0
            elif next_el in ['PE', 'OT']:
                next_length = lengths[i + 1] if i + 1 < len(lengths) else 0.0
                merged_elements.append(el)
                merged_lengths.append(length + next_length/2 + extra_length)
                extra_length = next_length/2
            else:
                merged_elements.append(el)
                merged_lengths.append(length + extra_length)
        else:
            pass

    return merged_elements, merged_lengths