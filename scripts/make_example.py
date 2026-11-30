"""Generate two synthetic 500 m all-SS examples; no measured records are needed."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('examples/synthetic'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    dt = 0.01
    time = np.arange(0, 8 + dt / 2, dt)
    shape = np.sin(2 * np.pi * time) * np.sin(np.pi * time / 8) ** 2
    cases = []
    for name, amplitude in [('small', 0.02), ('large', 25.0)]:
        displacement = amplitude * shape
        np.save(args.output / f'{name}.npy', displacement)
        np.savetxt(args.output / f'{name}.csv', np.column_stack([time, displacement]),
                   delimiter=',', header='time_s,displacement_cm', comments='')
        cases.append({'case_id': name, 'wave_file': f'{name}.npy',
                      'wave_dt_s': dt, 'wave_velocity_mps': 175., 'elements': ['SS'] * 90,
                      'metadata': {'origin': 'synthetic demonstration', 'amplitude_cm': amplitude}})
    manifest = {'defaults': {'diameter_name': '50', 'analysis_dt_s': dt,
                            'wave_unit': 'cm', 'element_length_m': 5.5, 'joint_length_m': .09,
                            'fail_strain_type': 'jSS', 'fail_strain_limit': .022,
                            'save_max_strain': True, 'save_recorders': False,
                            'quiet_opensees': True, 'output_root': 'results'}, 'cases': cases}
    (args.output / 'cases.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(args.output / 'cases.json')


if __name__ == '__main__':
    main()
