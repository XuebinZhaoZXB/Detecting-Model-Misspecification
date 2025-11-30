import numpy as np

def transform(x,lb=-np.inf,ub=np.inf):
    if(np.all(np.isneginf(lb)) and np.all(np.isposinf(ub))):
        tx = x
    elif(not np.any(np.isneginf(lb)) and np.all(np.isposinf(ub))):
        tx = np.log(x-lb)
    elif(np.all(np.isneginf(lb)) and not np.any(np.isposinf(ub))):
        tx = np.log(ub-x)
    else:
        tx = np.log(x-lb) - np.log(ub-x)

    return tx

def inv_transform(tx,lb=-np.inf,ub=np.inf):
    if(np.isscalar(lb)):
        lb = np.full(tx.shape[1],lb)
    if(np.isscalar(ub)):
        ub = np.full(tx.shape[1],ub)
    x = np.zeros_like(tx)

    if(np.all(np.isneginf(lb)) and np.all(np.isposinf(ub))):
        x = tx
    elif(not np.any(np.isneginf(lb)) and np.all(np.isposinf(ub))):
        x = lb + np.exp(tx)
    elif(np.all(np.isneginf(lb)) and not np.any(np.isposinf(ub))):
        x = ub - np.exp(tx)
    else:
        w = np.where(tx>=0.)
        x[w] = lb[w[1]] + (ub[w[1]]-lb[w[1]])/(1+np.exp(-tx[w]))
        w = np.where(tx<0.)
        x[w] = ub[w[1]] + (lb[w[1]]-ub[w[1]])/(1+np.exp(tx[w]))
        #x = lb + (ub-lb)/(1+np.exp(-tx))

    return x

def jacobian_trans_grad(grad, tx, lb=-np.inf, ub=np.inf):
    ''' This function calculates the gradient  with transform.
        Inputs:
            grad - gradient of data before transform
            tx   - transformed variables
            lb   - lower bounds
            ub   - upper bounds
        Outputs:
            trans_grad - gradient with transform
    '''

    if(np.isscalar(lb)):
        lb = np.full(tx.shape[1],lb)
    if(np.isscalar(ub)):
        ub = np.full(tx.shape[1],ub)

    exp_term = np.exp(tx)
    neg_exp_term = np.exp(-tx)
    trans_grad = np.zeros_like(tx)
    if(np.all(np.isneginf(lb)) and np.all(np.isposinf(ub))):
        trans_grad = grad
    elif(not np.any(np.isneginf(lb)) and np.all(np.isposinf(ub))):
        trans_grad = exp_term*grad - 1
    elif(np.isneginf(lb).all() and not np.isposinf(ub).any()):
        trans_grad = -exp_term*grad - 1
    else:
        w = np.where(tx>=0.)
        trans_grad[w] = neg_exp_term[w]*(ub[w[1]]-lb[w[1]])/(1+neg_exp_term[w])**2 * grad[w] + 1 - 2/(1+neg_exp_term[w])
        w = np.where(tx<0.)
        trans_grad[w] = exp_term[w]*(ub[w[1]]-lb[w[1]])/(1+exp_term[w])**2 * grad[w] + 1 - 2*exp_term[w]/(1+exp_term[w])

    return trans_grad
