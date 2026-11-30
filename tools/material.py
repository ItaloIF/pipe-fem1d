import openseespy.opensees as ops
from tools.units import *

def make_materials():
    # 101 : Elastic Steel
    E_steel = 206000.0 * MPa
    ops.uniaxialMaterial('Elastic', 101, E_steel)

    # 102 : Bilinear Join Steel
    strain01  = 0.00083
    stress01 = 110 * MPa
    strain02 = 0.06434
    stress02 = 260 * MPa
    ops.uniaxialMaterial('MultiLinear', 102, strain01, stress01, strain02, stress02)

    # 103 : Plastic PE and joint PE
    E_PE = 666.7 * MPa
    epsy = 0.03
    ops.uniaxialMaterial('ElasticPP', 103, E_PE, epsy)

    # 104 : Elastic PE
    E_PE = 666.7 * MPa
    ops.uniaxialMaterial('Elastic', 104, E_PE)
