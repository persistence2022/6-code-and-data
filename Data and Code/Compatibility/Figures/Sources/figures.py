from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'Data and Code'))
if __name__=='__main__':
    import options
    options.f16()
    import symmetry
    symmetry.fS28()
    import modespan
    modespan.fS29()
    import instruments
    instruments.fS30()
    import influence
    influence.fS31()
    import support
    support.fS32()
    import joint_domain
    joint_domain.fS33()
    import paired_decisions
    paired_decisions.fS34()
    import switching
    switching.fS35()
    import resources
    resources.fS36()
