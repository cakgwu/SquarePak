"""Static image of one packing (matplotlib)."""
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

from squarepak.geometry.core import bounds, vertices
from squarepak.models import Packing


def save_plot(p:Packing,path:str)->None:
    """Draw a packing with its enclosing square and save it as an image.

    Args:
        p (Packing): the packing.
        path (str): image file to write (format from the extension, e.g. .png).

    Returns:
        None.
    """
    fig,ax=plt.subplots(figsize=(7,7))
    for s in p.squares:
        ax.add_patch(Polygon(vertices(s),closed=True,facecolor='#6ca6d9',edgecolor='#19324d',linewidth=.6))
    xmin,ymin,xmax,ymax=bounds(p)
    side=max(xmax-xmin,ymax-ymin)
    ax.add_patch(Rectangle((xmin,ymin),side,side,fill=False,edgecolor='red',linewidth=1.5))
    ax.set_aspect('equal');ax.set_xlim(xmin-.2,xmin+side+.2);ax.set_ylim(ymin-.2,ymin+side+.2)
    ax.set_title(f'SquarePak n={p.n} | L={side:.8f}')
    fig.tight_layout();fig.savefig(path,dpi=180);plt.close(fig)
