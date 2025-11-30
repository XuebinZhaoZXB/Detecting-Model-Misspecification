import numpy as np
from scipy.spatial.distance import pdist, squareform

class SVGD():

    def __init__(self, h=-1):
        self.h = h

    def svgd_kernel(self, theta, h = -1):
        sq_dist = pdist(theta)
        pairwise_dists = squareform(sq_dist)**2
        if h < 0: # if h < 0, using median trick
            h = np.median(pairwise_dists)
            h = np.sqrt(0.5 * h / np.log(theta.shape[0]+1))

        # compute the rbf kernel
        #print("RBF kernel h: "+str(h))
        Kxy = np.exp( -pairwise_dists / h**2 / 2)

        dxkxy = -np.matmul(Kxy, theta)
        sumkxy = np.sum(Kxy, axis=1)
        for i in range(theta.shape[1]):
            dxkxy[:, i] = dxkxy[:,i] + np.multiply(theta[:,i],sumkxy)
        dxkxy = dxkxy / (h**2)
        return (Kxy, dxkxy)


    def update(self, x0, lnprob, method='msgd', n_iter = 1000, stepsize = 1e-3, maxstep=0.1, alpha=0.9,
            beta=0.999, debug = False):
        # Check input
        if x0 is None or lnprob is None:
            raise ValueError('x0 or lnprob cannot be None!')

        if method == 'msgd':
            theta = self.msgd(x0, lnprob, n_iter = n_iter, stepsize = stepsize, alpha = alpha, debug = debug)
        else:
            theta = 0
            print('Not supported optimizer')

        return theta


    def msgd(self, x0, lnprob, n_iter = 1000, stepsize = 1e-3, alpha = 0.9, debug = False):
        # Check input
        if x0 is None or lnprob is None:
            raise ValueError('x0 or lnprob cannot be None!')

        theta = np.copy(x0)
        misfits = np.zeros(n_iter)

        # sgd with momentum
        moment = np.zeros_like(theta)
        for iter in range(n_iter):
            if debug and (iter+1) % 50 == 0:
                print('iter ' + str(iter+1))
                print('loss ' + str(loss))
                #np.savetxt('intermediate_'+str(iter+1)+'.txt',theta)

            lnpgrad, loss = lnprob(theta, iter, n_iter)
            # calculating the kernel matrix
            kxy, dxkxy = self.svgd_kernel(theta, h = self.h)
            grad_theta = (np.matmul(kxy, lnpgrad) + dxkxy) / x0.shape[0]

            #moment[mask] = 0  # no moment for very small gradient
            moment = alpha * moment + stepsize * grad_theta
            theta = theta + moment
            misfits[iter]=loss

        # with open("./output/svgd_msgd_loss.txt","ab") as f:
        #     np.savetxt(f,misfits)

        return theta
