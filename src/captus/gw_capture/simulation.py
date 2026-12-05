import numpy as np
from astropy import constants as const
import astropy.units as u
from captus.gw_capture.calculations import b_minimum, compute_b_max, compute_capture_crossec, compute_semimajor_axis, orbital_period, coalescence_time, galactic_dm_maxwell_dist, neq_r_f
from captus.utils.calculations import integrate_gauss_legendre
from captus.gw_capture.plotting import plot_capture_cross_section, plot_coalescence_time, plot_n_eqs, plot_all_grids
from tdpy.numerics import arithmetic_midpoint
from tdpy.stellar import kilograms_to_solar_masses, solar_masses_to_kilograms

G = const.G.value  # [m^3 kg^-1 s^-2]
Hubble_time = 13.8e9  # [yr]

class GWCapture:
    def __init__(self, config_dict):
        self.name = config_dict.get('name', 'Typical_NS_PBH_Capture')
        self.Rs = config_dict.get('R_star', 11e3)  # [m], default for a typical neutron star
        self.Ms = config_dict.get('M_star', solar_masses_to_kilograms(1.4))  # [kg], default for a typical neutron star
        self.gridsize = config_dict.get('gridsize', 100)  # Default grid size
        self.M_pbh_values = config_dict.get('M_pbh_values', solar_masses_to_kilograms(np.logspace(-8, 1, self.gridsize)))  # [kg]
        self.v_inf_values = config_dict.get('v_inf_values', np.logspace(3, 6, self.gridsize))  # [m/s]
        # Rows index incoming speed. Columns index PBH mass throughout each grid.
        self.M_grid, self.V_grid = np.meshgrid(self.M_pbh_values, self.v_inf_values)  # [kg], [m/s]
        self.r = config_dict.get('r', 8)  # [kpc]
        self.bmax_limit = config_dict.get('bmax_limit', 1e7 * u.au.to(u.m))  # [m]
        self.v_inf_values_kms = [v.to(u.km/u.s).value for v in (self.v_inf_values * u.m/u.s)]  # [km/s]
        self.m_pbh_values_in_Msun = kilograms_to_solar_masses(self.M_pbh_values)  # [M_sun]

    def capture_cross_section(self):
        cross_section_grid = np.zeros_like(self.M_grid)  # [au^2]

        b_max_values = np.zeros_like(self.M_grid)  # [m]
        b_min_values = np.zeros_like(self.M_grid)  # [m]

        for i in range(self.gridsize):
            for j in range(self.gridsize):
                b_min = b_minimum(self.Ms, self.M_pbh_values[j], self.Rs, self.v_inf_values[i])  # [m]
                b_min_values[i, j] = b_min
                # print(equation(b_min_values, M_grid[i, j], M_star, V_grid[i, j]))
                b_max = compute_b_max(self.M_pbh_values[j], self.Ms, self.v_inf_values[i], b_min, self.bmax_limit)  # [m]
                b_max_values[i, j] = b_max
                # The annulus helper uses the same length units for both bounds.
                # this legacy grid stores its cross sections in AU squared.
                b_min_au = (b_min * u.m).to(u.au).value  # [au]
                # print(f'bmin: {b_min_au}')
                # print(f'p(e) at bmin: {p_e(eccentricity_original(b_min, m_pbh_values[j], M_star, v_inf_values[i]))}')
                # print(f'eccentricity at bmin: {eccentricity_original(b_min, m_pbh_values[j], M_star, v_inf_values[i])}')
                # print(f'equation(b_min): {equation(b_min, m_pbh_values[j], M_star, v_inf_values[i])}')
                # print(f'equation at bmax guess: {equation(b_min*1000000, m_pbh_values[j], M_star, v_inf_values[i])}')
                b_max_au = (b_max * u.m).to(u.au).value  # [au]
                cs = compute_capture_crossec(b_min_au, b_max_au)  # [au^2]
                # cs_au = (cs * u.m**2).to(u.au**2).value
                cross_section_grid[i, j] = cs  # [au^2]

        self.cross_section_grid = cross_section_grid
        self.b_min_values = b_min_values
        self.b_max_values = b_max_values

    def get_capture_cross_section(self, plot=False):
        if not hasattr(self, 'cross_section_grid'):
            self.capture_cross_section()
        if plot:
            plot_capture_cross_section(self.m_pbh_values_in_Msun, self.v_inf_values_kms, self.cross_section_grid, self.name, self.r)
        return self.cross_section_grid

    def _orbital_parameters(self):

        semaj_grid = np.zeros_like(self.M_grid)  # [au]
        eccentricity_grid = np.zeros_like(self.M_grid)
        orbital_period_grid = np.zeros_like(self.M_grid)  # [yr]

        for i in range(self.gridsize):
            for j in range(self.gridsize):
                Rb_ave = arithmetic_midpoint(self.b_min_values[i, j], self.b_max_values[i, j], divide=True)  # [m]
                # Use the midpoint of the allowed impact-parameter interval as
                # one representative post-capture orbit for this grid cell.
                a, e = compute_semimajor_axis(Rb_ave, self.M_grid[i, j], self.Ms, self.V_grid[i, j])  # [m], dimensionless
                semaj_grid[i, j] = (a*u.m).to(u.au).value  # [au]
                eccentricity_grid[i, j] = e
                orbital_period_grid[i, j] = orbital_period(self.M_grid[i, j], self.Ms, semaj_grid[i, j])  # [yr]

        self.semimajor_axis_grid = semaj_grid
        self.eccentricity_grid = eccentricity_grid
        self.orbital_period_grid = orbital_period_grid

    def get_orbital_parameters(self):
        if not hasattr(self, 'semimajor_axis_grid'):
            self._orbital_parameters()
        return self.semimajor_axis_grid, self.eccentricity_grid, self.orbital_period_grid

    def _coalescence_time(self):
        coaltime = np.full_like(self.M_grid, np.nan, dtype=float)  # [yr]

        for j in range(self.gridsize):
            for i in range(self.gridsize):
                b_ave = arithmetic_midpoint(self.b_min_values[i, j], self.b_max_values[i, j], divide=True)  # [m]
                b_max = self.b_max_values[i, j]  # [m]
                if not np.isfinite(b_max) or b_max <= 0 or b_ave >= b_max:
                    continue
                a0, e0 = compute_semimajor_axis(
                    (b_ave), 
                    self.M_grid[i, j],
                    self.Ms,
                    self.V_grid[i, j],
                )  # [m], dimensionless
                # Coalescence formula requires a bound ellipse: 0 <= e0 < 1 and a0 > 0
                if (not np.isfinite(a0)) or (not np.isfinite(e0)) or (a0 <= 0) or (e0 < 0) or (e0 >= 1):
                    continue

                t_sec = coalescence_time(self.V_grid[i, j], b_ave, b_max, self.M_grid[i, j], self.Ms)  # [s]
                t_yr = (t_sec * u.s).to(u.yr).value  # [yr]
                coaltime[i, j] = t_yr  # [yr]

        self.coalescence_time = coaltime

    def get_coalescence_time(self, plot=False):
        if not hasattr(self, 'coalescence_time'):
            self._coalescence_time()
        if plot:
            plot_coalescence_time(self.m_pbh_values_in_Msun, self.v_inf_values_kms, self.coalescence_time, self.name, self.r)
        return self.coalescence_time

    def _systems_in_eq(self):
        gridsize = self.M_grid.shape[0]
        n_eqs_perpbh = []
        n_eqs_grid = np.zeros_like(self.M_grid)
        neq_grid = np.zeros_like(self.M_grid)
        for j in range(gridsize):
            x_vals = []
            y_vals = []
            for i in range(gridsize):
                # print(m, M_star, R_star, v)
                v = self.v_inf_values[i]  # [m/s]
                cross_section = self.cross_section_grid[i, j]  # [au^2]
                if cross_section <= 0:
                    rate = 0.0  # [au^2 yr]
                else:
                    # For each speed, weight capture area by flux and mean lifetime.
                    # integrate these velocity-bin contributions below.
                    lifetime = self.coalescence_time[i, j]  # [yr]
                    term_rate = 1 / lifetime  # [1/yr]
                    v_km_s = (v * u.m / u.s).to(u.km / u.s).value  # [km/s]
                    f = galactic_dm_maxwell_dist(v=v_km_s, r=self.r)  # [yr/au]
                    v_inf_auyr = (v * u.m / u.s).to(u.au / u.yr).value  # [au/yr]
                    rate = f * cross_section * v_inf_auyr / term_rate  # [au^2 yr]
                y_vals.append(rate)
                x_vals.append(v)
                n_eqs_grid[i, j] = rate
                neq_rf = neq_r_f(self.M_grid[i, j], rate, rf=self.r)
                neq_grid[i, j] = neq_rf['Neq_pbh_f_bound']
            n_eq = integrate_gauss_legendre(x_vals, y_vals, n=100)
            # print(f'Capture rate for mPBH = {m_pbh_values[j]}:', n_eq)
            n_eqs_perpbh.append(n_eq)

        self.n_eqs_per_pbh = n_eqs_perpbh
        self.n_eqs = neq_grid

    def get_systems_in_eq(self, plot=False):
        if not hasattr(self, 'n_eqs'):
            self._systems_in_eq()
        if plot:
            plot_n_eqs(self.m_pbh_values_in_Msun, self.v_inf_values_kms, self.n_eqs, self.name, self.r)
        return self.n_eqs

    def get_systems_in_eq_per_pbh(self):
        if not hasattr(self, 'n_eqs_per_pbh'):
            self._systems_in_eq()
        return self.n_eqs_per_pbh

    def get_all_plots(self):
        if not hasattr(self, 'cross_section_grid'):
            self.capture_cross_section()
        if not hasattr(self, 'semimajor_axis_grid'):
            self._orbital_parameters()
        if not hasattr(self, 'coalescence_time'):
            self._coalescence_time()
        if not hasattr(self, 'n_eqs'):
            self._systems_in_eq()



        plot_all_grids(
            self.m_pbh_values_in_Msun,
            self.v_inf_values_kms,
            self.cross_section_grid,
            self.n_eqs,
            self.coalescence_time,
            self.name,
            self.r,
        )


        


