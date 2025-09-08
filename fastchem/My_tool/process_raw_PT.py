import numpy as np

PT = np.loadtxt('./My_tool/raw_PT.txt')
T = PT[:, 0]
P = PT[:, 1]
P = 10**P
newPT = np.zeros_like(PT)
newPT[:,0] = P
newPT[:,1] = T
# np.savetxt("./input/example_p_t_structures/sub_Neptune.dat", newPT, fmt='%1.5e')
with open("./input/example_p_t_structures/sub_Neptune.dat", 'w') as df:
    df.write("#Adiabatic P-T structure \n")
    df.write("#pressure in bar, temperature in K \n")
    np.savetxt(df, newPT, fmt='%1.5e')