# test python wrapper for fortran fmm 2d code

import numpy as np
from fmm import fm2d

srcx = np.random.rand(8)  # x coordinate of sources
srcy = np.random.rand(8)  # y coordinate of sources

recx = srcx
recy = srcy     # set sources and receivers location the same


mask = np.zeros((2,64),dtype=np.int32)      ## a flag to tell the program which travel time datum should be calculated
for i in range(8):
    for j in range(8):
        if(j>i):
             mask[0,i*8+j] = 1
             mask[1,i*8+j] = i*8 + j + 1

nx = 11     # number of grid in x direction
ny = 11     # number of grid in y direction
xmin = -5    # start location (km) in x direction
ymin = -5    # start location (km) in y direction
# nx, ny, dx and dy determine the region of your model

dx = 1      # spatial interval in x direction
dy = 1      # spatial interval in y direction
gdx = 5     # number of points used to interpolate between to two pixels in x direction
gdy = 5     # number of points used to interpolate between to two pixels in y direction
# this means the grid size will be decreased as dx/gdx and dy/gdy for fast marching

sdx = 4    
sext = 4    
# this means the grid size around the source (outforward to "sext" number of orginial grids) will be 
# decreased as original_size/sdx


vel = np.ones(121)   # velcocity field

print(srcx)
print(srcy)
print(vel)

data, dtdv = fm2d(vel,srcx,srcy,recx,recy,mask,nx,ny,xmin,ymin,dx,dy,gdx,gdy,sdx,sext)
# this will give you source-receiver travel time data and its corresponding gradient: dt/dv

