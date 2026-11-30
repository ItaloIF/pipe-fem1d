from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import openseespy.opensees as ops

from tools.base_model import set_model
from tools.material import make_materials
from tools.spring import define_ground_springs_for_sequence
from tools.units import *


def save_model_line_1D(model):
    Path(model['data']).mkdir(parents=True, exist_ok=True)
    with open(f"{model['data']}/model.pkl", 'wb') as file:
        pickle.dump(model, file)


def build_line_model(
    model_name,
    pipe_types,
    pipes,
    lengths=None,
    id_start=1,
    output_root=None,
    create_output_dirs=False,
    save_model=False,
):
    if lengths is None:
        lengths = [pipe_types[pipe]["length"] for pipe in pipes]

    model = set_model(model_name, output_root=output_root, create_dirs=create_output_dirs)
    model['id_start'] = id_start
    model['pipes'] = list(pipes)
    model['pipe_types'] = pipe_types
    model['lengths'] = list(lengths)
    model['elements'] = {pipe_type: [] for pipe_type in pipe_types}
    model['element_metadata'] = {pipe_type: [] for pipe_type in pipe_types}

    ops.wipe()
    ops.model('basic', '-ndm', 2, '-ndf', 2)
    make_materials()
    spring_ids = define_ground_springs_for_sequence(model['pipes'], pipe_types, model['lengths'])

    x = 0.0
    inode = id_start
    for i, pipe in enumerate(model['pipes']):
        length = model['lengths'][i]
        matID = pipe_types[pipe]['matID']
        springID = spring_ids[i]
        iele = inode
        area = pipe_types[pipe]['area']
        x_start = x
        x_end = x + length

        if inode == id_start:
            ops.node(inode, x_start, 0.0)
            ops.fix(inode, 0, 1)

        ops.node(inode + 1, x_end, 0.0)
        ops.fix(inode + 1, 0, 1)
        ops.node(IDNodeGround + inode, x_start + length * 0.5, 0.0)
        ops.node(IDNodeSpring + inode, x_start + length * 0.5, 0.0)
        ops.fix(IDNodeGround + inode, 1, 1)
        ops.fix(IDNodeSpring + inode, 0, 1)

        ops.element('Truss', iele, inode, IDNodeSpring + inode, area, matID)
        ops.element('Truss', IDEleExPipe + iele, IDNodeSpring + inode, inode + 1, area, matID)
        ops.element('zeroLength', IDEleSpring + iele, IDNodeGround + inode, IDNodeSpring + inode, '-mat', springID, '-dir', 1)
        model['elements'][pipe] += [iele, IDEleExPipe + iele]

        x_mid = x_start + length * 0.5
        model['element_metadata'][pipe].extend([
            {
                "element_id": iele,
                "pipe_type": pipe,
                "pipe_index": i,
                "half": "left",
                "node_i": inode,
                "node_j": IDNodeSpring + inode,
                "x_start_m": x_start / m,
                "x_end_m": x_mid / m,
                "x_mid_m": (x_start + x_mid) * 0.5 / m,
                "segment_x_start_m": x_start / m,
                "segment_x_end_m": x_end / m,
                "segment_center_m": x_mid / m,
                "length_m": (length * 0.5) / m,
            },
            {
                "element_id": IDEleExPipe + iele,
                "pipe_type": pipe,
                "pipe_index": i,
                "half": "right",
                "node_i": IDNodeSpring + inode,
                "node_j": inode + 1,
                "x_start_m": x_mid / m,
                "x_end_m": x_end / m,
                "x_mid_m": (x_mid + x_end) * 0.5 / m,
                "segment_x_start_m": x_start / m,
                "segment_x_end_m": x_end / m,
                "segment_center_m": x_mid / m,
                "length_m": (length * 0.5) / m,
            },
        ])
        x = x_end
        inode += 1

    ops.loadConst('-time', 0.0)
    if save_model:
        save_model_line_1D(model)
    return model


def pipe_1Dv3(model_name, pipe_types, pipes, lengths, diameter_name='50'):
    return build_line_model(model_name, pipe_types, pipes, lengths)


def pipe_1Dv2(model_name, pipe_types, elements, id_start = 1):
    pipes = get_pipes_from_elements(elements)
    return build_line_model(model_name, pipe_types, pipes, id_start=id_start)


def model_line_1D(model_name, pipe_types, pipes, id_start = 1):
    return build_line_model(model_name, pipe_types, pipes, id_start=id_start)


def recorder_line_1D(model):
    Path(model['data']).mkdir(parents=True, exist_ok=True)
    pipes = model['pipes']
    num_pipes = len(pipes)
    id_start = model['id_start']

    ops.recorder('Node', '-file', f"{model['data']}/ground_disp.out", '-time', '-nodeRange', IDNodeGround + id_start, IDNodeGround + num_pipes, '-dof', 1, 'disp')
    ops.recorder('Node', '-file', f"{model['data']}/pipes_center_disp.out", '-time', '-nodeRange', IDNodeSpring + id_start, IDNodeSpring + num_pipes, '-dof', 1, 'disp')
    ops.recorder('Node', '-file', f"{model['data']}/pipes_border_disp.out", '-time', '-nodeRange', id_start, num_pipes + 1, '-dof', 1, 'disp')
    ops.recorder('Element', '-file', f"{model['data']}/pipes_stressStrain_01.out", '-time', '-eleRange', id_start, num_pipes, '-material', 'stressStrain')
    ops.recorder('Element', '-file', f"{model['data']}/pipes_stressStrain_02.out", '-time', '-eleRange', IDEleExPipe + id_start, IDEleExPipe + num_pipes, '-material', 'stressStrain')
    ops.recorder('Element', '-file', f"{model['data']}/pipes_internalForce_01.out", '-time', '-eleRange', id_start, num_pipes, 'localForce')
    ops.recorder('Element', '-file', f"{model['data']}/pipes_internalForce_02.out", '-time', '-eleRange', IDEleExPipe + id_start, IDEleExPipe + num_pipes, 'localForce')
    ops.recorder('Element', '-file', f"{model['data']}/spring_stressStrain.out", '-time', '-eleRange', IDEleSpring + id_start, IDEleSpring + num_pipes, '-material', 'stressStrain')

    # ground coodinates
    with open(f"{model['data']}/ground_coor.out", 'w') as file:
        for i in range(id_start - 1, num_pipes):
            x, y = ops.nodeCoord(IDNodeGround + i + 1)
            file.write(f"{IDNodeGround + i + 1} {x} {y} \n")

    # pipe coordinates
    with open(f"{model['data']}/pipes_coor.out", 'w') as file:
        for i in range(id_start - 1, num_pipes + 1):
            x, y = ops.nodeCoord(i + 1)
            file.write(f"{i + 1} {x} {y} \n")

def ground_motion_line_1D(pipes, wave_array, wave_dt, wave_vel, id_start = 1, time_start = 0.0):

    ops.pattern('MultipleSupport', IDmultiPattern)

    num_pipes = len(pipes)
    for nodei in range(id_start, num_pipes + 1):
        x = ops.nodeCoord(IDNodeGround + nodei)[0]
        ti = x / wave_vel
        if time_start >= 0.0:
            wavei = np.concatenate((np.zeros(int((time_start + ti) / wave_dt)), wave_array))
            wavei = wavei[:len(wave_array)]
        else:
            wavei = np.concatenate((wave_array, np.zeros(int((time_start + ti) / wave_dt))))
            wavei = wavei[-len(wave_array):]

        ops.timeSeries('Path', IDtimeSeries + nodei, '-dt', wave_dt, '-values', *wavei)
        ops.groundMotion(IDgmSeries + nodei, 'Plain', '-disp',IDtimeSeries + nodei)
        ops.imposedMotion(IDNodeGround + nodei, 1, IDgmSeries + nodei, 1)

def force_time_series_in_node(id_start, time, force):
    ops.timeSeries('Path', IDForceSeries, '-time', *time, '-values', *force)
    ops.pattern('Plain', IDForcePattern, IDForceSeries)
    ops.load(id_start, 1.0, 0.0)

def reaction_force_behind_id_start(file_name, id_start, tmax, id_zero = 1, dt = 0.0005, dt_ext = 0.01):

    forces = np.loadtxt(file_name)
    start_index = 1 + (id_start - id_zero - 1) * 4
    time = forces[:,0]
    forces_i = forces[:, start_index : start_index + 4]
    force_i = forces_i[:, 2]

    time_next = dt * ( int(time[-1]/dt) + 1)
    time_extra = np.arange(time_next, tmax + dt, dt)
    time = np.concatenate((time, time_extra))

    force_extra = np.linspace(force_i[-1], 0, int(dt_ext/dt) + 1)
    force_i = np.concatenate((force_i, force_extra))
    force_i = np.concatenate((force_i, np.zeros(time_extra.size - force_extra.size)))
    return time, -force_i

def load_data_line_1D(model_name, data_list = [], model = None):
    if model is None:
        model = set_model(model_name)
        with open(f"{model['data']}/model.pkl", 'rb') as file:
            model = pickle.load(file)
        model['db'] = {}

    data_loaded = model['db'].keys()
    data_list = [data_name for data_name in data_list if data_name not in data_loaded]

    for data_name in data_list:
        model['db'][data_name] = np.loadtxt(f"{model['data']}/{data_name}.out")

    print('Model loaded.')
    return model

def get_pipes_from_elements(elements):
    pipes = [''] * ( len(elements)* 2 + 1) 
    pipes[0] = 'j' + elements[0]

    for i, ele in enumerate(elements):
        pipes[2*i + 1] = 'e' + ele
        pipes[2*i + 2] = 'j' + ele
        if ele == 'PE':
            pipes[2*i] = 'jPE'
    return pipes
