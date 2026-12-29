from common import emit, rows
import numpy as np
from common import C, MASS_MEV


def run():
    beta_1 = np.sqrt(1-(MASS_MEV/(1+MASS_MEV))**2)
    for row in rows("coriolis.csv"):
        a = float(row["coefficient_m_s"])
        beta = a/(0.01*C)
        if not 0 <= beta < 1:
            raise ValueError(row["row"])
        s = np.sqrt(1-beta**2)
        energy = MASS_MEV*beta**2/(s*(1+s))
        fraction = a/(C*beta_1)
        yield dict(row=row["row"], speed_m_s=beta*C, electron_MeV=energy[0],
                   proton_MeV=energy[1], electron_percent_1MeV=100*fraction[0],
                   proton_percent_1MeV=100*fraction[1])


if __name__ == "__main__":
    emit(__file__, run())
