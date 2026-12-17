"""Privacy accounting for the implemented mechanisms (Opacus RDP accountant, delta = 1e-5)."""
import math, sys
import pandas as pd
from opacus.accountants import RDPAccountant

N, K, T, DELTA = 317, 40, 50, 1e-5
ORDERS = RDPAccountant.DEFAULT_ALPHAS + [64, 80, 96, 128, 192, 256, 384, 512]

def eps(z, q, steps):
    a = RDPAccountant()
    for _ in range(steps):
        a.step(noise_multiplier=z, sample_rate=q)
    return a.get_epsilon(delta=DELTA, alphas=ORDERS)

rows = []
for s in (0.5, 0.8, 1.0, 1.5, 2.0):
    q = K / N
    rows.append(dict(sigma=s,
                     central_aggregate_view=eps(s, q, T),                 # calibrated noise, observer of the sum
                     client_aggregate_view=eps(s * math.sqrt(q * N), q, T),  # per-client noise sigma*C, observer of the sum
                     client_update_k6=eps(s, 1.0, 6),                     # server sees each update, k participations
                     client_update_k12=eps(s, 1.0, 12),
                     client_update_k50=eps(s, 1.0, 50)))
t = pd.DataFrame(rows)
t.to_csv(sys.argv[1] if len(sys.argv) > 1 else "privacy_accounting.csv", index=False)
print(t.to_string(index=False))
