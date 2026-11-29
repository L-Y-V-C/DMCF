#!/usr/bin/env python3
"""(PFC) Métrica de DualFluidNet (err_n1 / err_n2) calculada para DMCF.

Reproduce el protocolo de `evaluate_torch` de DualFluidNet (scripts/evaluate_network.py) con frame_skip = 20:
en cada escena de validación se parte del estado REAL en los cuadros 0, 20, 40, ...; el modelo predice t+1 y,
a partir de su propia predicción, t+2. Se reporta la distancia euclidiana media por partícula al GT (en mm)
y la distancia de Wasserstein 1D sobre las coordenadas aplanadas (emd_n1 / emd_n2), como en DualFluidNet.
No modifica el código del repo: solo reemplaza Simulator.run_rollout en tiempo de ejecución, y termina tras
escribir <output_dir>/nstep_dfn.json (no escribe los hdf5 del test).

Uso (mismos argumentos que run_pipeline.py; split test = valid en nuestro dataset, por el symlink test -> valid):
  python pfc_nstep_dfn.py --cfg_file configs/Liquid3d_comp20k.yml --dataset_path DATA --ckpt_path CKPT --split test \
      --pipeline.data_generator.test.time_end 1000 --pipeline.data_generator.test.cnt 20 --pipeline.output_dir OUT
"""
import json
import os

import numpy as np
import tensorflow as tf
from scipy.stats import wasserstein_distance
from tqdm import tqdm

import run_pipeline
from pipelines.simulator import Simulator

FRAME_SKIP = 20


def run_nstep(self, inputs, timesteps=2):
    def state(data, t):
        return [tf.convert_to_tensor(data['pos'][t]), tf.convert_to_tensor(data['vel'][t]),
                tf.convert_to_tensor(data['grav'][t]) if data['grav'][0] is not None else None, None,
                tf.convert_to_tensor(data['box'][0]), tf.convert_to_tensor(data['box_normals'][0])]

    self.run_inference([state(inputs[0], 0)])  # inicialización (igual que el original)
    e1, e2, w1, w2, starts = [], [], [], [], 0
    for d in tqdm(inputs, 'n-step'):
        T = d['pos'].shape[0]
        for t in range(0, T - 3, FRAME_SKIP):  # DFN exige que existan t+1, t+2 y t+3 en la escena
            o1 = self.run_inference([state(d, t)])[0]
            o2 = self.run_inference([o1])[0]
            p1, p2 = np.asarray(o1[0]), np.asarray(o2[0])
            g1, g2 = d['pos'][t + 1], d['pos'][t + 2]
            e1.append(np.linalg.norm(p1 - g1, axis=-1).mean())
            e2.append(np.linalg.norm(p2 - g2, axis=-1).mean())
            w1.append(wasserstein_distance(p1.ravel(), g1.ravel()))
            w2.append(wasserstein_distance(p2.ravel(), g2.ravel()))
            starts += 1
    res = {'err_n1_mm': 1000 * float(np.mean(e1)), 'err_n2_mm': 1000 * float(np.mean(e2)),
           'emd_n1': float(np.mean(w1)), 'emd_n2': float(np.mean(w2)),
           'escenas': len(inputs), 'muestras': starts, 'frame_skip': FRAME_SKIP}
    out = os.path.join(self.cfg.output_dir, 'nstep_dfn.json')
    os.makedirs(self.cfg.output_dir, exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)
    print('NSTEP', json.dumps(res), flush=True)
    os._exit(0)


Simulator.run_rollout = run_nstep

if __name__ == '__main__':
    run_pipeline.main()
