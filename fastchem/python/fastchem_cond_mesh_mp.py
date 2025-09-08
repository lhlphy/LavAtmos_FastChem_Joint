
import pyfastchem
from save_output import saveChemistryOutput, saveCondOutput, saveMonitorOutput, saveChemistryOutputPandas, saveMonitorOutputPandas, saveCondOutputPandas
import numpy as np
import os
import matplotlib.pyplot as plt
from astropy import constants as const

import numpy as np
import multiprocessing

#生成一个 4 位的随机数，作为文件夹名称
random_number = np.random.randint(1000, 10000)
#define the directory for the output
#here, we currently use the standard one from FastChem
output_dir = f'../fastchem/output/{random_number}/'
print(output_dir)
#the chemical species we want to plot later
# Al, Mg chemistry
plot_species = ['Al1O1', 'Al1O2',  'Al2O1', 'Al2O2', 'Mg1O1', 'Mg2', 'O2', 'O1Si1', 'O2Si1']
plot_species_labels = ['AlO', 'AlO2',  'Al2O', 'Al2O2', 'MgO', 'Mg2', 'O2', 'SiO', 'SiO2']

#the default condensate data doesn't use the Hill notation
plot_species_cond = ['Fe(s,l)', 'MgSiO3(s,l)', 'Mg2SiO4(s,l)', 'Al2O3(s,l)', 'CaO(s,l)', 'SiO(s)', 'SiO2(s,l)', 'CaTiO3(s)']
plot_species_cond_safe = plot_species_cond.copy()
plot_species_cond_safe.append('none') 
print(plot_species_cond)

def pressure_to_height_from_PT(P, T, P0_index=0, z0=0.0, Rs=287.0, g=9.81):
    """
    根据给定的一维廓线 P (Pa) 和 T (K) 计算对应的高度 z (m)。

    Parameters
    ----------
    P : array-like, shape (N,)
        压强廓线（Pa）。可以是递减或递增的序列（函数会自动处理方向）。
    T : array-like, shape (N,)
        温度廓线（K），与 P 一一对应。
    P0_index : int, optional
        参考点在数组中的索引（默认 0），该点高度为 z0。
    z0 : float, optional
        参考点高度（m），默认 0.0。
    Rs : float or array-like, optional
        比气体常数 R_s (J/kg/K)。可以是标量或与 P 大小相同的数组（若 g 或 Rs 随 z 变化）。
        默认 287 J/kg/K（干空气）。
    g : float or array-like, optional
        重力加速度 (m/s^2)。可以是标量或与 P 大小相同的数组。

    Returns
    -------
    z : ndarray, shape (N,)
        与输入 P 对应的高度数组（m）。满足 z[P0_index] = z0。

    Notes
    -----
    - 要求 P 和 T 长度相同且 >= 2。
    - 函数通过对 f = T/P 关于 P 做累积梯形积分计算：
      I(P_i) = \int_{P0}^{P_i} T(P')/P' dP'.
      然后 z = z0 - (Rs/g) * I(P).
    """
    P = np.asarray(P, dtype=float)
    T = np.asarray(T, dtype=float)
    if P.shape != T.shape:
        raise ValueError("P and T must have the same shape.")
    if P.size < 2:
        raise ValueError("Need at least 2 points to integrate.")

    # 如果 Rs 或 g 是标量，扩展为数组用于按点计算；否则须与 P 长度匹配
    if np.isscalar(Rs):
        Rs_arr = np.full_like(P, float(Rs))
    else:
        Rs_arr = np.asarray(Rs, dtype=float)
        if Rs_arr.shape != P.shape:
            raise ValueError("Rs must be scalar or same shape as P.")

    if np.isscalar(g):
        g_arr = np.full_like(P, float(g))
    else:
        g_arr = np.asarray(g, dtype=float)
        if g_arr.shape != P.shape:
            raise ValueError("g must be scalar or same shape as P.")

    # 按原数组顺序计算累积积分；但积分方向要以 P0_index 为起点
    # 我们先构造从 0->i 的累积积分（基于原 P 排列）
    f = T / P  # 被积函数 f(P) = T(P)/P

    # cumulative trapezoidal integral I_k = ∫_{P[0]}^{P[k]} f dP
    dp = np.diff(P)
    mid = 0.5 * (f[:-1] + f[1:])
    cum_int_from_start = np.concatenate(([0.0], np.cumsum(mid * dp)))  # shape N

    # 我们需要 I(P) 相对于 P0_index： I(P_i) = ∫_{P[P0_index]}^{P[i]} f dP
    I = cum_int_from_start - cum_int_from_start[P0_index]

    # 对于 Rs/g 可能随 P 而变的情况，近似按区间平均处理：
    # compute factor F_i = ∫_{P0}^{P_i} (Rs/g) * f dP  ≈ cumulative trapezoid of (Rs/g * f)
    factor = Rs_arr / g_arr
    mid_factor = 0.5 * (factor[:-1] * f[:-1] + factor[1:] * f[1:])
    cum_factor_int = np.concatenate(([0.0], np.cumsum(mid_factor * dp)))
    F = cum_factor_int - cum_factor_int[P0_index]

    # 最终 z = z0 - F
    z = z0 - F

    return z

def pressure_to_height(P, P0=1e5, T0=288.0, g=9.81, Rs=189.2, gamma=1.4):
    """
    Convert pressure to altitude in an adiabatic atmosphere.

    Parameters
    ----------
    P : float or array
        Pressure (Pa).
    P0 : float, optional
        Reference pressure at z=0 (Pa). Default 1e5 Pa.
    T0 : float, optional
        Reference temperature at z=0 (K). Default 288 K.
    g : float, optional
        Gravity acceleration (m/s^2). Default 9.81.
    Rs : float, optional
        Specific gas constant (J/kg/K). For dry air ~287 J/kg/K.
    gamma : float, optional
        Heat capacity ratio (cp/cv). For diatomic gas ~1.4.

    Returns
    -------
    z : float or array
        Altitude corresponding to given pressure (m).
    """

    cp = gamma * Rs / (gamma - 1.0)  # specific heat capacity at constant pressure
    z = (cp * T0 / g) * (1.0 - (P / P0)**((gamma - 1.0) / gamma))
    return z


def Column_density(Z_list, number_density_list, M):
    """
    计算柱密度
    输入: Z_list (m), number_density_list (cm^-3)
    输出: 柱密度 (kg m^-2)
    """
    number_density_list = np.array(number_density_list) * 1e6  # cm^-3 -> m^-3
    Total_number = 0
    for i, z in enumerate(Z_list):
        if i == 0:
            Total_number += number_density_list[i] * Z_list[i+1]/2
        elif i == len(Z_list)-1:
            Total_number += number_density_list[i] * (Z_list[i]-Z_list[i-1])/2
        else:
            Total_number += number_density_list[i] * (Z_list[i+1]-Z_list[i-1])/2
    return Total_number * M / 6.02214e23  # 转化为 kg m^-2
  
def get_density_and_mol(species_list, filename="../fastchem/input/density_data.txt", strict=True):
    """
    从文件读取 species, density, Mol_number（文件以逗号分隔，但 species 可能含逗号）
    返回按 species_list 顺序的两个 numpy 数组：density_species, mol_species

    参数:
      species_list: list of str
      filename: str
      strict: bool
        True: 如果某个 species 没找到就抛 KeyError
        False: 找不到则在对应位置返回 np.nan 并继续

    注意: 文件中可包含注释行（以 '#' 开头）或空行，会被跳过。
    """
    density_dict = {}
    mol_dict = {}

    with open(filename, "r") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                continue
            # 从右侧最多分成 3 段： species, density, Mol_number
            parts = [p.strip() for p in line.rsplit(",", 2)]
            if len(parts) != 3:
                # 跳过无法解析的行（或可以把这里改成 logging.warning）
                continue
            species, density_str, mol_str = parts
            try:
                density_dict[species] = float(density_str)
                mol_dict[species] = float(mol_str)
            except ValueError:
                # 如果数字解析失败就跳过该行
                continue

    density_list = []
    mol_list = []
    missing = []
    for sp in species_list:
        key = sp.strip()
        if key in density_dict:
            density_list.append(density_dict[key])
            mol_list.append(mol_dict[key])
        else:
            missing.append(key)
            if strict:
                raise KeyError(f"'{key}' not found in {filename}")
            else:
                density_list.append(np.nan)
                mol_list.append(np.nan)

    return np.array(density_list), np.array(mol_list)


def cond_mesh(frac, Tsurf, M_species):
    """Function to calculate the condensation curves for a list of surface temperatures and vaporized fractions.

    Parameters
    ----------
    vaporized_frac_list : list of float
        List of vaporized fractions to calculate the condensation curves for.
    Tsurf_list : list of float, optional
        List of surface temperatures to calculate the condensation curves for, by default np.arange(2000,3000,100)

    """
    print(f"Calculating condensation for frac = {frac}, Tsurf = {Tsurf} K")
    #we read in a p-T structure 
    data = np.loadtxt(f"../fastchem/input/p_t_structures_mesh/adiabatic_{Tsurf}_"+frac+".dat")
    
    #and extract temperature and pressure values
    temperature = data[:,1]
    pressure = data[:,0]

    # create a FastChem object
    fastchem = pyfastchem.FastChem(
    f"../fastchem/input/element_ab_mesh/rock_vapor_{Tsurf}_"+frac+".dat", 
    '../fastchem/input/logK/logK_wo_ions.dat',
    '../fastchem/input/logK/logK_condensates_clear3.dat',
    1)
    fastchem.setParameter('accuracyElementConservation', 1e-3)
    fastchem.setParameter('nbIterationsChem', 10000)
    fastchem.setParameter('nbIterationsCond', 10000)
    fastchem.setParameter('nbIterationsNewton', 10000)
    fastchem.setParameter('nbIterationsBisection', 10000)
    fastchem.setParameter('nbIterationsNelderMead', 10000)
    fastchem.setParameter('nbSwitchToNewton', 10000)
    fastchem.setParameter('accuracyChem', 1e-5)
    fastchem.setParameter('accuracyCond', 1e-5)
    fastchem.setParameter('accuracyNewton', 1e-5)
    

    #we could also create a FastChem object by using the parameter file
    #note, however, that the file locations in the parameter file are relative
    #to the location from where this Python script is called from
    # fastchem = pyfastchem.FastChem('../fastchem/input/parameters_py.dat', 1)

    #create the input and output structures for FastChem
    input_data = pyfastchem.FastChemInput()
    output_data = pyfastchem.FastChemOutput()

    input_data.temperature = temperature
    input_data.pressure = pressure

    #use equilibrium condensation
    # input_data.equilibrium_condensation = True

    #this would turn on the rainout condensation approach
    input_data.rainout_condensation = True


    #run FastChem on the entire p-T structure
    fastchem_flag = fastchem.calcDensities(input_data, output_data)


    #convergence summary report
    print("FastChem reports:")
    print("  -", pyfastchem.FASTCHEM_MSG[fastchem_flag])
    # if fastchem_flag == pyfastchem.FASTCHEM_NO_CONVERGENCE:
    #     return -1

    if np.amin(output_data.element_conserved[:]) == 1:
        print("  - element conservation: ok")
    else:
        print("  - element conservation: fail")


    #convert the output into a numpy array
    number_densities = np.array(output_data.number_densities)
    number_densities_cond = np.array(output_data.number_densities_cond)


    #check if output directory exists
    #create it if it doesn't
    os.makedirs(output_dir, exist_ok=True)

    #check the gas-phase species we want to plot and get their indices from FastChem
    plot_species_indices = []
    plot_species_symbols = []

    for i, species in enumerate(plot_species):
        index = fastchem.getGasSpeciesIndex(species)

        if index != pyfastchem.FASTCHEM_UNKNOWN_SPECIES:
            plot_species_indices.append(index)
            plot_species_symbols.append(plot_species_labels[i])
        else:
            print("Species", species, "to plot not found in FastChem")


    #check the condensates we want to plot and get their indices from FastChem
    plot_species_indices_cond = []
    plot_species_symbols_cond = []

    for i, species in enumerate(plot_species_cond):
        index = fastchem.getCondSpeciesIndex(species)

        if index != pyfastchem.FASTCHEM_UNKNOWN_SPECIES:
            plot_species_indices_cond.append(index)
            plot_species_symbols_cond.append(plot_species_cond[i])
        else:
            print("Species", species, "to plot not found in FastChem")
        
    # calculate the domain species according to column density (kg/m^2)
    Height = pressure_to_height(pressure, P0=pressure[0], T0=temperature[0], g=10) 
    domain_species = -1 
    max_column_density = 0.0
    with open(output_dir + "log.txt", "a") as lf:
        for i, species in enumerate(plot_species_cond):
            col_den = Column_density(Height, number_densities_cond[:, plot_species_indices_cond[i]], M_species[i])
            lf.write(f"{plot_species_cond_safe[i]}  {col_den} \n")
            if col_den > max_column_density:
                max_column_density = col_den
                domain_species = i
    
    # Domain_matrix[k_index] = domain_species
    print(f"The species with the highest column density is {plot_species_cond_safe[domain_species]} with a column density of {max_column_density:.4e} kg/m^2")
    with open(output_dir + "log.txt", "a") as lf:
        lf.write(f"For frac = {frac}, Tsurf = {Tsurf} K, the species with the highest column density is {plot_species_cond_safe[domain_species]} with a column density of {max_column_density:.4e} kg/m^2\n")
    return domain_species
    
    
def multiprocess_cond(vaporized_frac_list, Tsurf_list = np.arange(2000,3000,100)):
    #get density
    print('The folder index: ', random_number)
    print('The output directory is: ', output_dir)
    print('vaporized_frac_list: ', vaporized_frac_list)
    print('Tsurf_list: ', Tsurf_list)
    density_species, M_species = get_density_and_mol(plot_species_cond)

    #store resulte
    # Domain_matrix = np.zeros((len(vaporized_frac_list), len(Tsurf_list)), dtype=object)
    # Domain_matrix = multiprocessing.Array('d', len(vaporized_frac_list)*len(Tsurf_list))  
    # processes = []

    # for k1, frac in enumerate(vaporized_frac_list):
    #     for k2, Tsurf in enumerate(Tsurf_list):
    #         k_index = k1 * len(Tsurf_list) + k2
    #         process = multiprocessing.Process(target=cond_mesh, args=(frac, Tsurf, k_index, Domain_matrix, M_species))
    #         processes.append(process)
    #         process.start()
            
    # for process in processes:
    #     process.join()
             
    # # Save the domain matrix to a text file
    # Domain_matrix = np.array(Domain_matrix).reshape((len(vaporized_frac_list), len(Tsurf_list)))
    
    args_list = [(frac, Tsurf, M_species) for frac in vaporized_frac_list for Tsurf in Tsurf_list]
    
    with multiprocessing.Pool(processes=5) as pool:
        Domain_matrix = pool.starmap(cond_mesh, args_list)
        
    print(Domain_matrix)
    Domain_matrix = np.array(Domain_matrix)
    print(Domain_matrix)
    Domain_matrix = np.array(Domain_matrix).reshape((len(vaporized_frac_list), len(Tsurf_list)))
    Domain_matrix_sp = np.array(plot_species_cond_safe)[Domain_matrix.astype(int)]
    
    np.save(output_dir + "condensation_domain_matrix.npy", Domain_matrix)
    np.savetxt(output_dir + "condensation_domain_matrix.txt", Domain_matrix_sp, fmt="%s", delimiter=";")
        


if __name__ == "__main__":
    # vaporized_frac_list = ['0', '0.2', '0.4', '0.6']
    vaporized_frac_list = ['0']
    Tsurf_list = np.arange(2700,3100,100)
    os.makedirs(output_dir, exist_ok=True)
    with open(output_dir + "log.txt", "a") as lf:
        lf.write(f"The folder index: {random_number}\n")
        lf.write(f"The output directory is: {output_dir}\n")
        lf.write(f"vaporized_frac_list: {vaporized_frac_list}\n")
        lf.write(f"Tsurf_list: {Tsurf_list}\n")
    multiprocess_cond(vaporized_frac_list, Tsurf_list)




# #and plot everything...
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 6))

# for i in range(0, len(plot_species_symbols)):
#   ax1.plot(number_densities[:, plot_species_indices[i]]/gas_number_density, pressure)
  
# ax1.set_xlim(1e-10,1.1)
# ax1.set_title("Gas phase")

# ax1.set(xscale='log', yscale = 'log')
# ax1.set_ylim(ax1.get_ylim()[::-1])

# ax1.set(xlabel = 'Mixing ratios', ylabel = 'Pressure (bar)')
# ax1.legend(plot_species_symbols)


# for i in range(0, len(plot_species_symbols_cond)):
#   ax2.plot(number_densities_cond[:, plot_species_indices_cond[i]], pressure)

# ax2.set_xlim(left=1e5)
# ax2.set_title("Condensates")

# ax2.set(xscale='log', yscale = 'log')
# ax2.set_ylim(ax2.get_ylim()[::-1])

# ax2.set(xlabel = 'Number density (cm$^{-3}$)', ylabel = 'Pressure (bar)')
# ax2.legend(plot_species_symbols_cond)


# # plt.show()

# #we could also save the figure as a pdf
# plt.savefig(output_dir + f"/fastchem_fig_{frac}.pdf")
