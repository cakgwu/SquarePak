import math
from squarepak.models import Square,Packing

def grid(n:int)->Packing:
    if not 1<=n<=1000:
        raise ValueError("n must be between 1 and 1000")
    cols=math.ceil(math.sqrt(n))
    return Packing.from_squares((Square(float(i%cols)+0.5,float(i//cols)+0.5,0.0)
                                 for i in range(n)),"grid")
