
import pyfastchem
from save_output import saveChemistryOutput, saveMonitorOutput, saveChemistryOutputPandas, saveMonitorOutputPandas
import numpy as np
import os
import matplotlib.pyplot as plt
from astropy import constants as const


#we read in a p-T structure for a brown dwarf
data = np.loadtxt("./fastchem/input/example_p_t_structures/adiabatic.dat")

#and extract temperature and pressure values
temperature = data[:,1]
pressure = data[:,0]

#define the directory for the output
#here, we currently use the standard one from FastChem
output_dir = './fastchem/output'


#the chemical species we want to plot later
#note that the standard FastChem input files use the Hill notation
# plot_species = ['Al1O1', 'Al1O2', 'Al2', 'Al2O1', 'Al2O2', 'Ca2', 'Ca1O1', 'Fe1O1', 'Fe1H2O2', 'K1O1', 'K2', 'Mg1O1', 'Mg2', 'Mn1O1', 'Na2', 'Na1O1', 'O1Ti1', 'O2Ti1', 'O2', 'O3', 'C1Si1', 'C1Si2', 'C2Si1', 'C2Si2', 'O1Si1', 'O2Si1', 'Si2', 'Si3']
# #for the plot labels, we therefore use separate strings in the usual notation
# plot_species_labels = ['AlO', 'AlO2', 'Al2', 'Al2O', 'Al2O2', 'Ca2', 'CaO', 'FeO', 'Fe(OH)2', 'KO', 'K2', 'MgO', 'Mg2', 'MnO', 'Na2', 'NaO', 'TiO', 'TiO2', 'O2', 'O3', 'SiC', 'SiC2', 'C2Si', 'C2Si2', 'SiO', 'SiO2', 'Si2', 'Si3']

# Al, Mg chemistry
plot_species = ['Al1O1', 'Al1O2',  'Al2O1', 'Al2O2', 'Mg1O1', 'Mg2', 'O2']
plot_species_labels = ['AlO', 'AlO2',  'Al2O', 'Al2O2', 'MgO', 'Mg2', 'O2']

# # Na, K, Fe, Ti chemistry
# plot_species = ['Na2', 'Na1O1', 'K2', 'K1O1', 'Fe1O1', 'Fe1H2O2', 'O1Ti1', 'O2Ti1']
# plot_species_labels = ['Na2', 'NaO', 'K2', 'KO', 'FeO', 'FeOH', 'TiO', 'TiO2']

# # Si chemistry
# plot_species = ['O1Si1', 'O2Si1', 'Si2', 'Si3', 'O2', 'O3']
# plot_species_labels = ['SiO', 'SiO2', 'Si2', 'Si3', 'O2', 'O3']

#First, we have to create a FastChem object
fastchem = pyfastchem.FastChem(
 './fastchem/input/element_abundances/rock_vapor.dat', 
 './fastchem/input/logK/logK_wo_ions.dat',
 1)


#we could also create a FastChem object by using the parameter file
#note, however, that the file locations in the parameter file are relative
#to the location from where this Python script is called from
#fastchem = pyfastchem.FastChem('../input/parameters_py.dat', 1)



#create the input and output structures for FastChem
input_data = pyfastchem.FastChemInput()
output_data = pyfastchem.FastChemOutput()

input_data.temperature = temperature
input_data.pressure = pressure


#run FastChem on the entire p-T structure
fastchem_flag = fastchem.calcDensities(input_data, output_data)

print("FastChem reports:")
print("  -", pyfastchem.FASTCHEM_MSG[fastchem_flag])

if np.amin(output_data.element_conserved[:]) == 1:
  print("  - element conservation: ok")
else:
  print("  - element conservation: fail")



#check if output directory exists
#create it if it doesn't
os.makedirs(output_dir, exist_ok=True)


#save the monitor output to a file
saveMonitorOutput(output_dir + '/monitor.dat', 
                  temperature, pressure, 
                  output_data.element_conserved,
                  output_data.fastchem_flag,
                  output_data.nb_iterations,
                  output_data.nb_chemistry_iterations,
                  output_data.nb_cond_iterations,
                  output_data.total_element_density,
                  output_data.mean_molecular_weight,
                  fastchem)

#this would save the output of all species
saveChemistryOutput(output_dir + '/chemistry.dat', 
                    temperature, pressure, 
                    output_data.total_element_density, 
                    output_data.mean_molecular_weight, 
                    output_data.number_densities, 
                    fastchem)

#this saves only selected species (here the species we also plot)
saveChemistryOutput(output_dir + '/chemistry_select.dat', 
                    temperature, pressure, 
                    output_data.total_element_density, 
                    output_data.mean_molecular_weight, 
                    output_data.number_densities, 
                    fastchem,
                    plot_species)


#save the monitor output to a file
#here, the data is saved as a pandas DataFrame inside a pickle file
# saveMonitorOutputPandas(output_dir + '/monitor.pkl', 
#                   temperature, pressure, 
#                   output_data.element_conserved,
#                   output_data.fastchem_flag,
#                   output_data.nb_iterations,
#                   output_data.nb_chemistry_iterations,
#                   output_data.nb_cond_iterations,
#                   output_data.total_element_density,
#                   output_data.mean_molecular_weight,
#                   fastchem)

#this would save the output of all species
#here, the data is saved as a pandas DataFrame inside a pickle file
# saveChemistryOutputPandas(output_dir + '/chemistry.pkl',
#                     temperature, pressure,
#                     output_data.total_element_density,
#                     output_data.mean_molecular_weight,
#                     output_data.number_densities,
#                     fastchem)



#check the species we want to plot and get their indices from FastChem
plot_species_indices = []
plot_species_symbols = []

for i, species in enumerate(plot_species):
  index = fastchem.getGasSpeciesIndex(species)

  if index != pyfastchem.FASTCHEM_UNKNOWN_SPECIES:
    plot_species_indices.append(index)
    plot_species_symbols.append(plot_species_labels[i])
  else:
    print("Species", species, "to plot not found in FastChem")


#convert the output into a numpy array
number_densities = np.array(output_data.number_densities)


#total gas particle number density from the ideal gas law 
#used later to convert the number densities to mixing ratios
gas_number_density = pressure*1e6 / (const.k_B.cgs * temperature)


#and plot...
for i in range(0, len(plot_species_symbols)):
  fig = plt.plot(number_densities[:, plot_species_indices[i]]/gas_number_density, pressure)

plt.xscale('log')
plt.yscale('log')
plt.gca().set_ylim(plt.gca().get_ylim()[::-1])

plt.xlabel("Mixing ratios")
plt.ylabel("Pressure (bar)")
plt.legend(plot_species_symbols)

# plt.show()

#we could also save the figure as a pdf
plt.savefig(output_dir + '/fastchem_fig.pdf')
