#####################################################################
Detecting Model Misspecification in Bayesian Inverse Problems
#####################################################################

This repository contains the code to reproduce the seismic travel time tomography example in the manuscript: 
*Detecting Model Misspecification in Bayesian Inverse Problems via Variational Gradient Descent*.


Requirements
--------------
numpy, cython, scipy, matplotlib


Installation
------------

In the ``Variational/fmm`` folder, run

.. code-block:: sh

    make
    python setup.py build_ext --inplace

to compile the fast marching method code.

The SVGD code is adapted from [https://github.com/xin2zhang/VIP](https://github.com/xin2zhang/VIP).