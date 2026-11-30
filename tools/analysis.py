import openseespy.opensees as ops
from tools.units import *
from tqdm import tqdm
import numpy as np


def _finalize_max_strain(model):
    max_strain = model.get('max_strain')
    if not isinstance(max_strain, dict):
        return

    for key, values in max_strain.items():
        if isinstance(values, np.ndarray):
            max_strain[key] = values.tolist()


def _check_strain_limit(model, pipe_type, strain_limit):
    if pipe_type not in model.get('elements', {}):
        raise ValueError(f"Pipe type not found in model elements: {pipe_type}")

    elements = model['elements'][pipe_type]
    max_strain = 0.0
    max_strain_id = None

    for ele_tag in elements:
        stress_strain = ops.eleResponse(ele_tag, '-material', 'stressStrain')
        strain = abs(stress_strain[1])
        if strain > max_strain:
            max_strain = strain
            max_strain_id = ele_tag

    if max_strain >= strain_limit:
        return True, max_strain_id, max_strain
    return False, max_strain_id, max_strain

def analysis_configurations(IDconfig):
    if IDconfig == 1:

        Tol = 0.001
        maxNumIter = 10000

        NewmarkGamma = 0.5
        NewmarkBeta = 0.25

        ops.system('ProfileSPD')
        ops.constraints('Transformation')
        ops.test('NormDispIncr', Tol, maxNumIter)
        ops.algorithm('NewtonLineSearch', 0.8)
        ops.numberer('RCM')
        ops.integrator('Newmark', NewmarkGamma, NewmarkBeta)
        ops.analysis('Transient')

    elif IDconfig == 2:

        Tol = 0.001
        maxNumIter = 10000

        NewmarkGamma = 0.5
        NewmarkBeta = 0.25

        ops.system('UmfPack')
        ops.constraints('Transformation')
        ops.test('EnergyIncr', 1.0e-6, maxNumIter)
        ops.algorithm('ModifiedNewton')
        ops.numberer('RCM')
        ops.integrator('Newmark', NewmarkGamma, NewmarkBeta)
        ops.analysis('Transient')

    elif IDconfig == 3:

        Tol = 0.001
        maxNumIter = 10000

        NewmarkGamma = 0.5
        NewmarkBeta = 0.25

        ops.system('UmfPack')
        ops.constraints('Transformation')
        ops.test('NormDispIncr', Tol, maxNumIter)
        ops.algorithm('NewtonLineSearch', 0.8)
        ops.numberer('RCM')
        ops.integrator('Newmark', NewmarkGamma, NewmarkBeta)
        ops.analysis('Transient')

    elif IDconfig == 4:

        Tol = 0.001
        maxNumIter = 10000

        NewmarkGamma = 0.5
        NewmarkBeta = 0.25

        ops.system('UmfPack')
        ops.constraints('Transformation')
        ops.test('NormDispIncr', Tol, maxNumIter)
        ops.algorithm('KrylovNewton')
        ops.numberer('RCM')
        ops.integrator('Newmark', NewmarkGamma, NewmarkBeta)
        ops.analysis('Transient')

    else:
        raise ValueError('Configuration not implemented yet')
    
    return None

def analysis_variable_dt(
    model,
    dt,
    tmax,
    variable_dt = True,
    dt_factor = 0.1,
    dt_min = 0.000001,
    reduction_steps = 5000,
    tqdm_flag = True,
    save_strain = False,
    fail_strain_type = None,
    fail_strain_limit = None,
):
    dt_base = dt
    tx = ops.getTime()
    i = 0
    j = 0
    if save_strain:
        model['max_strain'] = {}
        for type in model['elements'].keys():
            model['max_strain'][type] = np.zeros(len(model['elements'][type]))

    iterator = tqdm(total=tmax, desc="Processing") if tqdm_flag else None

    try:
        while tx < tmax - dt_base / 2:
            if variable_dt:
                i += 1
                ok = ops.analyze(1, dt)
                if j == 1:
                    dt = dt_base
                elif j > 1:
                    j = j - 1
                if ok == 0:
                    if iterator and i % 100 == 0:
                        iterator.set_postfix({"dt": dt})
                        iterator.update(float(f'{ops.getTime():.4f}') - iterator.n)

                    if save_strain:
                        for type in model['elements'].keys():
                            elements = model['elements'][type]
                            for k, eleTag in enumerate(elements):
                                stressStrain = ops.eleResponse(eleTag, '-material', 'stressStrain')
                                strain = abs(stressStrain[1])
                                if strain > model['max_strain'][type][k]:
                                    model['max_strain'][type][k] = strain

                    if fail_strain_type is not None and fail_strain_limit is not None:
                        reached_limit, limit_ele_tag, limit_strain = _check_strain_limit(
                            model,
                            fail_strain_type,
                            fail_strain_limit,
                        )
                        if reached_limit:
                            if save_strain:
                                _finalize_max_strain(model)
                            return 1, ops.getTime(), {
                                "reason": "strain_limit",
                                "pipe_type": fail_strain_type,
                                "strain_limit": fail_strain_limit,
                                "element_id": limit_ele_tag,
                                "strain": limit_strain,
                            }
                else:
                    dt = dt * dt_factor
                    j = reduction_steps
                    if dt < dt_min:
                        if save_strain:
                            _finalize_max_strain(model)
                        return -1, ops.getTime(), {"reason": "dt_min"}
            else:
                i += 1
                ok = ops.analyze(1, dt)
                if ok != 0:
                    print(f"Analysis failed at time: {ops.getTime()}")
                    if save_strain:
                        _finalize_max_strain(model)
                    return -1, ops.getTime(), {"reason": "analysis_failed"}
                
                if iterator and i % 100 == 0:
                    iterator.set_postfix({"dt": dt})
                    iterator.update(float(f'{ops.getTime():.4f}') - iterator.n)

                if fail_strain_type is not None and fail_strain_limit is not None:
                    reached_limit, limit_ele_tag, limit_strain = _check_strain_limit(
                        model,
                        fail_strain_type,
                        fail_strain_limit,
                    )
                    if reached_limit:
                        if save_strain:
                            _finalize_max_strain(model)
                        return 1, ops.getTime(), {
                            "reason": "strain_limit",
                            "pipe_type": fail_strain_type,
                            "strain_limit": fail_strain_limit,
                            "element_id": limit_ele_tag,
                            "strain": limit_strain,
                        }
            tx = ops.getTime()
    finally:
        if iterator:
            iterator.close()

    if save_strain:
        _finalize_max_strain(model)
    
    return 0, ops.getTime(), None

def analysis_variable_dt_max_strain(model, dt, tmax, dt_factor = 0.1, dt_min = 0.000001, reduction_steps = 5000, print_log = True):
    limit_strain = model['max_strain']['limit']
    pipe_type  = model['max_strain']['type']
    elements = model['elements'][pipe_type]
    

    dt_base = dt
    tx = 0.0
    i = 0
    j = 0
    with tqdm(total=tmax, desc="Processing") as pbar:
        max_strain = 0.0
        max_strainID = 0
        while tx < tmax:
            tx += dt
            i += 1
            ok = ops.analyze(1, dt)
            if j == 1:
                dt = dt_base
            elif j > 1:
                j = j - 1
            if ok == 0:
                for eleTag in elements:
                    stressStrain = ops.eleResponse(eleTag, '-material', 'stressStrain')
                    strain = abs(stressStrain[1])
                    if strain > max_strain:
                        max_strain = strain
                        max_strainID = eleTag
                if max_strain > limit_strain:
                    print(f"Max Strain: {max_strain:.6e}, Ele ID: {max_strainID}, Time: {ops.getTime():.6f} s")
                    return max_strainID
                
                if i % 100 == 0 and print_log:
                    pbar.set_postfix({"dt": dt, "Max Strain": max_strain})
                    pbar.update(float(f'{ops.getTime():.4f}') - pbar.n)
            else:
                if print_log:
                    # print(f"Analysis failed at time: {ops.getTime()}")
                    dt = dt * dt_factor
                    j = reduction_steps
                    if dt < dt_min:
                        print(f"Minimum dt reached: {dt_min}")
                        return -1
    return 0

def analysis_variable_dt_max_strain_records(model, dt, tmax, dt_factor = 0.1, dt_min = 0.000001, reduction_steps = 5000, print_log = True):
    limit_strain = model['max_strain']['limit']
    pipe_type  = model['max_strain']['type']
    elements = model['elements'][pipe_type]
    
    dt_base = dt
    tx = 0.0
    i = 0
    j = 0
    max_strain = 0.0
    max_strainID = 0
    while tx < tmax:
        tx += dt
        i += 1
        ok = ops.analyze(1, dt)
        if j == 1:
            dt = dt_base
        elif j > 1:
            j = j - 1
        if ok == 0:
            for eleTag in elements:
                stressStrain = ops.eleResponse(eleTag, '-material', 'stressStrain')
                strain = abs(stressStrain[1])
                if strain > max_strain:
                    max_strain = strain
                    max_strainID = eleTag
            if max_strain > limit_strain:
                print(f"Max Strain: {max_strain:.6e}, Ele ID: {max_strainID}, Time: {ops.getTime():.6f} s")
                return 1, max_strainID, max_strain, ops.getTime()
            
            if i % 100 == 0 and print_log:
                print(f"Time: {ops.getTime():.4f}, dt: {dt}, Max Strain: {max_strain}")
        else:
            if print_log:
                print(f"Analysis failed at time: {ops.getTime():.4f}")
            dt = dt * dt_factor
            j = reduction_steps
            if dt < dt_min:
                print(f"Minimum dt reached: {dt_min}")
                return -1, max_strainID, max_strain, ops.getTime()
    return 0, max_strainID, max_strain, 0.0
