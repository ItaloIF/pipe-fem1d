from source.configurations import configurations_to_elements, merge_joints_diffs_to_SS


def test_configurations_to_elements_creates_joint_sequence():
    elements, lengths = configurations_to_elements(["SS", "PE", "OT"], 5.5, 0.09)

    assert elements == ["SS", "jPE", "PE", "jPE", "OT"]
    assert lengths == [5.5, 0.09, 5.5, 0.09, 5.5]


def test_merge_joints_keeps_sequence_lengths_aligned():
    elements, lengths = configurations_to_elements(["SS", "OT", "PE"], 5.5, 0.09)
    merged_elements, merged_lengths = merge_joints_diffs_to_SS(elements, lengths)

    assert len(merged_elements) == len(merged_lengths)
    assert merged_elements[0] == "SS"
