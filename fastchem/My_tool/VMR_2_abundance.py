import numpy as np
import os

# 定义每个分子包含的元素原子数
molecule_composition = {
    "H2": {"H": 2},
    "CO": {"C": 1, "O": 1},
    "CO2": {"C": 1, "O": 2},
    "CH4": {"C": 1, "H": 4},
    "O2": {"O": 2},
    "H2O": {"H": 2, "O": 1},
    "Fe": {"Fe": 1},
    "Mg": {"Mg": 1},
    "SiO": {"Si": 1, "O": 1},
    "Na": {"Na": 1}
}

# 需要输出的元素列表（顺序固定，缺失的元素置 0.00）
elements_list = ["H", "C", "N", "O", "Na", "Mg", "Si", "Fe"]

def read_vmr(filename):
    vmr_dict = {}
    with open(filename, "r") as f:
        for line in f:
            if line.strip():
                species, value = line.split()
                vmr_dict[species] = float(value)
    return vmr_dict

def compute_element_abundance(vmr_dict):
    element_counts = {}

    # 统计所有元素原子数
    for mol, vmr in vmr_dict.items():
        if mol not in molecule_composition:
            continue
        for elem, num in molecule_composition[mol].items():
            element_counts[elem] = element_counts.get(elem, 0) + num * vmr

    # 氢的原子数
    H_count = element_counts.get("H", 0)

    abundances = {}
    for elem in elements_list:
        count = element_counts.get(elem, 0.0)
        if H_count > 0 and count > 0:
            abundances[elem] = np.log10(count / H_count) + 12
        else:
            abundances[elem] = 0.0  # 没有的元素置为 0.00

    return abundances

if __name__ == "__main__":
    filename = "./My_tool/vmr.txt"    # 输入的文件路径
    vmr_dict = read_vmr(filename)
    abundances = compute_element_abundance(vmr_dict)
    
    print("Elemental Abundances (EA):")
    for elem, ea in abundances.items():
        print(f"{elem:>2} : {ea:.3f}")

    # 确保输出目录存在
    outdir = "./input/element_abundances"
    os.makedirs(outdir, exist_ok=True)
    outfile = os.path.join(outdir, "sub_Neptune.dat")

    with open(outfile, "w") as f:
        for elem in elements_list:
            f.write(f"{elem:<2}  {abundances[elem]:.2f}\n")

    print(f"结果已写入 {outfile}")


