"""Separate baseline visits (before any loss) for both cohorts, so the limit on change comes only from the reference cohort."""
from experiment import *
def base(seed):
    l,k,_=traits(seed); return Person(seed,l,k).battery(0.,TESTS,99)[1]
if __name__=='__main__':
    with Pool(2) as P: np.savez_compressed('base.npz',r=np.array(P.map(base,range(10000,10300),4)),e=np.array(P.map(base,range(20000,20300),4)))
