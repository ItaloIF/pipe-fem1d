mm = 1.0
cm = 10.0 * mm
m = 1000.0 * mm

# Force units
N = 1.0                    # Base unit: newton
kN = 1000.0 * N            # 1 kilonewton = 1000 newtons
kgf = 9.81 * N              # Kilogram-force

# Time unit
sec = 1.0                  # Base unit: second

# Stress units
MPa = 1 * N / (mm ** 2)     

# Area and volume units
cm2 = cm * cm              # cm^2 for area
mm2 = mm * mm              # mm^2 for area
cm3 = cm ** 3              # cm^3 for volume
mm3 = mm ** 3              # mm^3 for volume
cm4 = cm ** 4              # cm^4 for moment of inertia

# Gravitational acceleration
g = 9.81 * m / (sec ** 2)  # gravitational acceleration in m/s^2

# Models Constants
IDSpringBase = 200
IDNodeSpring = 10000
IDNodeGround = 20000
IDEleExPipe  = 10000
IDEleSpring  = 20000

IDmultiPattern = 10000
IDtimeSeries = 20000
IDgmSeries   = 30000

IDForcePattern = 40000
IDForceSeries = 50000
