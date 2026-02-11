/*! \file	GenJacPoly.cu
 *
 * \brief	See the book: J. Shen, T. Tang and L. Wang, Spectral Methods:
 *				Algorithms, Analysis and Applications, Springer Series in
 *				Compuational Mathematics, 41, Springer, 2011.
 */

#include "Head.h"
#include "Data.h"
#include "DataOperators.h"
#include "Mytimer.h"
#include "Functs.h"


/**
 * \brief	obtain general Jacobi polynomials and inner product matrices;
 */
void fn_obt_system_gen_Jac_poly ( stu_GJP_var	*sGJPv )
{
	printf(" <========== Generate GJPs ==========> \n\n");
    checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

    /* memory allocation; */
    fn_GJP_memory_allocation (sGJPv);

    /* obtain LGL nodes and weights; */
	fn_obt_Leg_Gau_Lob (sGJPv->x, sGJPv->w, sGJPv->xlen);
    fn_tvec_D2Z ( sGJPv->w, sGJPv->w_Z );

    /* obtain general Jacobi polynomial; */
	fn_obt_gen_Jac_poly (sGJPv, sGJPv->d0JJ, 0);
    fn_obt_gen_Jac_poly (sGJPv, sGJPv->d1JJ, 1);
    fn_obt_gen_Jac_poly (sGJPv, sGJPv->d2JJ, 2);
    fn_tvec_D2Z ( sGJPv->d0JJ, sGJPv->d0JJ_Z );
	fn_tvec_D2Z ( sGJPv->d2JJ, sGJPv->d2JJ_Z );
    if ( strcmp(model_type, "LP") == 0 )
	{
		fn_obt_gen_Jac_poly (sGJPv, sGJPv->d3JJ, 3);
		fn_obt_gen_Jac_poly (sGJPv, sGJPv->d4JJ, 4);
        fn_tvec_D2Z ( sGJPv->d4JJ, sGJPv->d4JJ_Z );
	}

    /**
	 * obtain the inner product matrices; 
	 *		CSR sparse matrix;
	 * meanwhile save data;
	 */
    sGJPv->innSMatd0JJ = fn_innSMat_gen_Jac_poly(sGJPv, sGJPv->d0JJ, 0, 1e-8);
    sGJPv->innSMatd1JJ = fn_innSMat_gen_Jac_poly(sGJPv, sGJPv->d1JJ, 1, 1e-8);
    sGJPv->innSMatd2JJ = fn_innSMat_gen_Jac_poly(sGJPv, sGJPv->d2JJ, 2, 1e-8);
    if ( strcmp(model_type, "LP") == 0 )
	{
		sGJPv->innSMatd3JJ = fn_innSMat_gen_Jac_poly(sGJPv, sGJPv->d3JJ, 3, 1e-8);
		sGJPv->innSMatd4JJ = fn_innSMat_gen_Jac_poly(sGJPv, sGJPv->d4JJ, 4, 1e-8);
	}

    /* [-1, 1] to [-L, L] */
    double alpha = sGJPv->x_range;
    checkCudaErrors( cublasDscal(sGJPv->cuBlasHandle, sGJPv->xlen, &alpha, sGJPv->x.val, 1) );
    /* d0JJ.' * diag(w) */
	checkCudaErrors( cublasZdgmm( sGJPv->cuBlasHandle, CUBLAS_SIDE_RIGHT, sGJPv->nd, sGJPv->xlen, sGJPv->d0JJ_Z.val, sGJPv->nd, sGJPv->w_Z.val, 1, sGJPv->d0JJw_Z.val, sGJPv->nd) );

    /* save x and w */
    fn_Dtvec_save ( sGJPv->x, "x.dat" );
    fn_Dtvec_save ( sGJPv->w, "w.dat" );
    fn_Dtvec_save ( sGJPv->d0JJ, "d0GJP.dat" );

    fn_DtCSRmat_save ( sGJPv->innSMatd0JJ, "d0GJPsmat.dat" );
    fn_DtCSRmat_save ( sGJPv->innSMatd1JJ, "d1GJPsmat.dat" );
    fn_DtCSRmat_save ( sGJPv->innSMatd2JJ, "d2GJPsmat.dat" );

    fn_tvec_free_g<double> (sGJPv->d0JJ);
    fn_tvec_free_g<double> (sGJPv->d1JJ);
    fn_tvec_free_g<double> (sGJPv->d2JJ);
    if ( strcmp(model_type, "LP") == 0 )
	{
        fn_tvec_free_g<double> (sGJPv->d3JJ);
        fn_tvec_free_g<double> (sGJPv->d4JJ);
    }

    checkCudaErrors( cudaDeviceSynchronize() );
    timer.pause();
	printf("\n\t ***** time cost of GJPs: %f seconds *****\n\n", 
			timer.get_current_time());
}


/**
 * \brief	Construct the inner product matrices;
 *
 * \param	sGJPv			the structure body for GJP;
 * \param	dsJJ			the general Jacobi polynomial; can be replaced by d1JJ, d2JJ, d3JJ, d4JJ;
 * \param	TOL				the maximal allowable tolerance for sparse CCS matrix;
 *
 * \return	innSMatdsJJ		(dsJJ, dsJJ)_{w} = dsJJ.' * diag(w) * dsJJ; a sparse matrix;
 *							dsJJ.': (nd)x(xlen); 
 *							diag(w): (xlen)x(xlen); 
 *							dsJJ: (xlen)x(nd);
 */
tCSRmat<double> fn_innSMat_gen_Jac_poly (	stu_GJP_var		*sGJPv,
											tvec<double>	dsJJ, 
                                            int			order,
                                            double		TOL )
{
	int		nd		= sGJPv->nd;
	int		xlen	= sGJPv->xlen;
    double  alpha   = 1.0;
    double  beta    = 0.0;

	/**
	 * calculate (dsJJ, dsJJ)_{w} = dsJJ.' * diag(w) * dsJJ;
	 * firstly calculate dsJJ.' * diag(w);
	 *		corresponding to column transformation;
	 */
	/* dsJJ.' * diag(w) */
	tvec<double> dsJJ_Mult_w = fn_tvec_init_g <double> ( nd*xlen );
	checkCudaErrors( cublasDdgmm( sGJPv->cuBlasHandle, CUBLAS_SIDE_RIGHT, nd, xlen, 
								    dsJJ.val, nd, sGJPv->w.val, 1, dsJJ_Mult_w.val, nd) );
    
    /* (dsJJ, dsJJ)_{w} = dsJJ.' * diag(w) * dsJJ */
    tvec<double> innSMatdsJJ_dense = fn_tvec_init_g <double> ( nd*nd );
    fn_Dtvec_setValue ( innSMatdsJJ_dense, 0.0 );
    checkCudaErrors( cublasDgemm( sGJPv->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_T, nd, nd, xlen,
								    &alpha, dsJJ_Mult_w.val, nd, dsJJ.val, nd, &beta, innSMatdsJJ_dense.val, nd) );

    /* remove small numbers; */
    int blockSize = 256;
    int numBlocks = ( innSMatdsJJ_dense.len + blockSize - 1) / blockSize;
    kernel_rm_small_num <<<numBlocks, blockSize>>> ( innSMatdsJJ_dense.val,
                                                     innSMatdsJJ_dense.len,
                                                     TOL );
    /*---------------------------------*/
    /*   innSMatdsJJ dense to sparse   */
    /*---------------------------------*/
    /* create a dense and sparse matrix descriptor; */ 
    cusparseDnMatDescr_t denseDescr;
    cusparseSpMatDescr_t sparseDescr;
    void* dBuffer = NULL;
    size_t bufferSize = 0;
    int *d_csr_offsets;
    checkCudaErrors( cudaMalloc((void**) &d_csr_offsets, (nd + 1) * sizeof(int)) );
    /* create dense matrix; */
    checkCudaErrors(cusparseCreateDnMat(&denseDescr, nd, nd, nd, innSMatdsJJ_dense.val, CUDA_R_64F, CUSPARSE_ORDER_ROW));

    /* create sparse matrix in CSR format; */
    checkCudaErrors( cusparseCreateCsr(&sparseDescr, nd, nd, 0,
                                      d_csr_offsets, NULL, NULL,
                                      CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                      CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F) );
    
    /* allocate an external buffer if needed; */
    checkCudaErrors( cusparseDenseToSparse_bufferSize(
                                        sGJPv->cuSparseHandle, denseDescr, sparseDescr,
                                        CUSPARSE_DENSETOSPARSE_ALG_DEFAULT,
                                        &bufferSize) );
    checkCudaErrors( cudaMalloc(&dBuffer, bufferSize) );

    /* execute Sparse to Dense conversion; */
    checkCudaErrors( cusparseDenseToSparse_analysis(
                                        sGJPv->cuSparseHandle, denseDescr, sparseDescr,
                                        CUSPARSE_DENSETOSPARSE_ALG_DEFAULT,
                                        dBuffer) );
    /* get number of non-zero elements; */
    int64_t num_rows_tmp, num_cols_tmp, nnz;
    checkCudaErrors( cusparseSpMatGetSize(sparseDescr, &num_rows_tmp, &num_cols_tmp, &nnz) );

    /* allocate CSR column indices and values; */
	tCSRmat<double> innSMatdsJJ = fn_tCSRmat_init_g <double> ( nd, nd, nnz );
    /* reset offsets, column indices, and values pointers; */
    checkCudaErrors( cusparseCsrSetPointers(sparseDescr, d_csr_offsets, innSMatdsJJ.JA,
                                           innSMatdsJJ.val) );
    /* execute Sparse to Dense conversion; */
    checkCudaErrors( cusparseDenseToSparse_convert(sGJPv->cuSparseHandle, denseDescr, sparseDescr,
                                        CUSPARSE_DENSETOSPARSE_ALG_DEFAULT,
                                        dBuffer) );
    checkCudaErrors( cudaMemcpy(innSMatdsJJ.IA, d_csr_offsets, 
							sizeof(int)*(nd+1), cudaMemcpyDeviceToDevice));
    
    
    fn_tvec_free_g <double> ( dsJJ_Mult_w );
    fn_tvec_free_g <double> ( innSMatdsJJ_dense );
    checkCudaErrors(cudaFree(dBuffer));
    checkCudaErrors( cudaFree(d_csr_offsets) );
    checkCudaErrors( cusparseDestroyDnMat(denseDescr) );
    checkCudaErrors( cusparseDestroySpMat(sparseDescr) );

	return innSMatdsJJ;
}


/**
 * \brief    CUDA kernel: Set elements in the array to zero if their absolute value is less than TOL.
 *
 * \param    src   Input/output array pointer (on device)
 * \param    len   Length of the array
 * \param    TOL   Threshold; elements with absolute value less than TOL will be set to zero
 */
__global__ void kernel_rm_small_num ( double *src, int len, double TOL)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i < len )
    {
        if ( fabs(src[i]) < TOL )
        {
            src[i] = 0.0;
        }
    }
}


/**
 * \brief	Construct General Jacobi polynomial, see Shen, Wang and Tang book Chp 6;
 *
 * \param	sGJPv	the structure body about GJP;
 * \param	dsJJ	the s-th derivative of GJP;
 * \param	order	the derivative order; 0, 1, 2,...
 */
void fn_obt_gen_Jac_poly	(	stu_GJP_var		*sGJPv,
								tvec<double>	dsJJ, 
									int			order )
{
    double	jAlpha	= sGJPv->alpha;		
	double	jBeta	= sGJPv->beta;	
	int		nd		= sGJPv->nd;	
	int		xlen	= sGJPv->xlen;

    /* obtain Jacobi polynomial; */
	tvec<double> dsJpoly = fn_tvec_init_g<double> ( xlen*(nd+order) );
    dsJpoly.row = xlen;     dsJpoly.col = nd+order;
	fn_obt_Jac_poly ( sGJPv->x, dsJpoly, jAlpha-order, jBeta-order );

    /* obtain general Jacobi polynomial; */
    int blockSize = 256;
    int numBlocks = (dsJJ.len + blockSize - 1) / blockSize;
    kernel_obt_gen_Jac_poly <<<numBlocks, blockSize>>> ( dsJJ.val, dsJpoly.val,
                                                         sGJPv->x.val,
                                                         sGJPv->x_range,
                                                         jAlpha, jBeta,
                                                         xlen, nd,
                                                         order );

    fn_tvec_free_g <double> (dsJpoly);
}


/**
 * \brief    CUDA kernel: Compute the general Jacobi polynomial (or its derivatives) at given points.
 *
 * This kernel calculates the values of the s-th derivative of the general Jacobi polynomial
 * at specified nodes, using precomputed Jacobi polynomials and the provided parameters.
 *
 * \param    dsJJ      Output array for the s-th derivative of the general Jacobi polynomial
 * \param    dsJpoly   Input array of Jacobi polynomials (possibly higher order)
 * \param    x         Input array of node coordinates
 * \param    x_range   The range of x (scaling factor)
 * \param    jAlpha    Jacobi polynomial parameter alpha
 * \param    jBeta     Jacobi polynomial parameter beta
 * \param    xlen      Number of nodes
 * \param    nd        Number of degrees (polynomial order)
 * \param    order     Derivative order (0 for polynomial itself, 1 for first derivative, etc.)
 */
__global__ void kernel_obt_gen_Jac_poly ( double *dsJJ,
                                          double *dsJpoly,
                                          double *x,
                                          double x_range,
                                          double jAlpha,
                                          double jBeta,
                                          int xlen, 
                                          int nd,
                                          int order )
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ( idx < xlen*nd )
    {
        int i = idx / nd;
        int j = idx % nd;

        /**
		 * (1-x)^{k-m} * (1+x)^{l-m}; 
		 *		see README_interface;
		 */
		double xTmp = pow(1.0 - x[i], jAlpha-order) * 
				      pow(1.0 + x[i], jBeta-order);
        /* calculate coefficient; */
		double coefTmp = pow(-2.0, order);
        for (int k = j+1; k <= j+order; k++)
            coefTmp *= k;
        coefTmp /= pow(x_range, order);
        /* calculate general Jacobi polynomial; */
        dsJJ[i*nd+j] = coefTmp * xTmp * dsJpoly[i*(nd+order) + j+order];
    }
}


/**
 * \brief	obtain Jacobi polynomial;
 *			see page 74;
 *
 * \param	y		the Jacobi polynomial about x;
 *
 * \note!	x.len = y.row;
 */
void fn_obt_Jac_poly	(	tvec<double>	x,
							tvec<double>	y, 
								double		jAlpha,
								double		jBeta )
{
    int xlen = x.len;
    int n = y.col -1;

    int blockSize = 256;
    int numBlocks = (xlen + blockSize - 1) / blockSize;

    if ( n == 0 )
    {
        // J_{0}(x) = 1;
        fn_Dtvec_setValue (y, 1.0);
    }
    else if ( n==1 )
    {
        // J_{1}(x) = 0.5(alpha+beta+2)x + 0.5(alpha-beta);
        kernel_obt_Jac_poly_1 <<<numBlocks, blockSize>>> (y.val, x.val, jAlpha, jBeta, xlen, y.col);
    }
    else
    {
        kernel_obt_Jac_poly_n <<<numBlocks, blockSize>>> (y.val, x.val, jAlpha, jBeta, xlen, y.col);
    }
}


/**
 * \brief    CUDA kernel: Compute Jacobi polynomials of degree n ≥ 2 at given points using recurrence.
 *
 * This kernel evaluates Jacobi polynomials of arbitrary degree (n ≥ 2) for a set of input nodes x,
 * using the three-term recurrence relation with parameters alpha and beta.
 *
 * \param    y      Output array for Jacobi polynomial values (row-major, size xlen * col)
 * \param    x      Input array of node coordinates
 * \param    jAlpha Jacobi polynomial parameter alpha
 * \param    jBeta  Jacobi polynomial parameter beta
 * \param    xlen   Number of nodes
 * \param    col    Number of polynomial degrees (columns in y)
 */
__global__ void kernel_obt_Jac_poly_n ( double *y,
                                        double *x,
                                        double jAlpha,
                                        double jBeta,
                                        int xlen,
                                        int col)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if ( i < xlen )
    {
        double abc, a, b, c;
        double J0, J1, J2;
        double jAB = jAlpha + jBeta;
        J0 = 1.0;                                                   y[i*col+0] = J0;
        J1 = 0.5*(jAlpha+jBeta+2.0)*x[i] + 0.5*(jAlpha-jBeta);      y[i*col+1] = J1;
        J2 = 0.0;

        for (int k = 1; k < col-1; k++)
        {
            /**
             * three-term recurrence relation; (ignoring alpha, beta);
             * J_{k+1}(x) = (a_{k}x - b_{k}) J_{k}(x) - c_{k} J_{k-1}(x), k = 1,2,...  
             * abc = 2(k+1)(k+alpha+beta+1)(2k+alpha+beta); 
             * a_{k} = (2k+alpha+beta)(2k+alpha+beta+1)(2k+alpha+beta+2)/abc; 
             * b_{k} = (beta^2-alpha^2)(2k+alpha+beta+1)/abc; 
             * c_{k} = 2(k+alpha)(k+beta)(2k+alpha+beta+2)/abc;
             */
            /* coefficients; */
            abc = 2.0*(k+1.0)*(k+jAB+1.0)*(2.0*k+jAB);
            a = (2.0*k+jAB)*(2.0*k+jAB+1.0)*(2.0*k+jAB+2.0);
            b = jAB*(jBeta-jAlpha)*(2.0*k+jAB+1.0);
            c = 2.0*(k+jAlpha)*(k+jBeta)*(2.0*k+jAB+2.0);
            /* update Jacobi polynomial; */
            J2 = (a*x[i]-b) * J1 - c*J0;
            J2 /= abc;
            J0 = J1, J1 = J2;
            y[i*col + k+1] = J2;
        }
    }
}


/**
 * \brief    CUDA kernel: Compute Jacobi polynomials of degree 0 and 1 at given points.
 *
 * This kernel evaluates the Jacobi polynomials of degree 0 and 1 for a set of input nodes x,
 * using the explicit formulas with parameters alpha and beta.
 *
 * \param    y      Output array for Jacobi polynomial values (row-major, size xlen * col)
 * \param    x      Input array of node coordinates
 * \param    jAlpha Jacobi polynomial parameter alpha
 * \param    jBeta  Jacobi polynomial parameter beta
 * \param    xlen   Number of nodes
 * \param    col    Number of polynomial degrees (columns in y)
 */
__global__ void kernel_obt_Jac_poly_1 ( double *y,
                                        double *x,
                                        double jAlpha,
                                        double jBeta,
                                        int xlen,
                                        int col)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if ( i < xlen )
    {
        y[i*col + 0] = 1.0;
        y[i*col + 1] = 0.5*(jAlpha+jBeta+2.0)*x[i] + 0.5*(jAlpha-jBeta);
    }
}

/**
 * \brief	obtain Legendre-Gauss-Lobatto (LGL) nodes and weights by Newton method;
 *			see page 99;
 * \param	x:		the LGL nodes;
 * \param	w:		the corresponding weights;
 * \param   n:      xlen
 */
void fn_obt_Leg_Gau_Lob		(	tvec<double>	x,
								tvec<double>	w,
									int			n )
{
	/* Compute the initial guess of the interior LGL points; */
    // N: sections; NN: internal count
	int N = n-1, NN = N-1;
    tvec<double> sigma = fn_tvec_init_g<double> ( N );
    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;
    kernel_obt_sigma <<<numBlocks, blockSize>>> (sigma.val, N);

    /* memory allocation; */
	tvec<double> x0 = fn_tvec_init_g<double> ( NN );
	tvec<double> y  = fn_tvec_init_g<double> ( NN );
	tvec<double> dy = fn_tvec_init_g<double> ( NN );
    tvec<double> gradient = fn_tvec_init_g<double> ( NN );
	fn_Dtvec_setValue ( x0, 0.0);
    fn_Dtvec_setValue ( y,  0.0);
    fn_Dtvec_setValue ( dy, 0.0);

    /* boundary values; */
    kernel_PosiSetValue <<<1,1>>> ( x.val, 0, -1.0 );
    kernel_PosiSetValue <<<1,1>>> ( x.val, N,  1.0 );
    kernel_PosiSetValue <<<1,1>>> ( w.val, 0, 2.0/N/(N+1.0) );
    kernel_PosiSetValue <<<1,1>>> ( w.val, N, 2.0/N/(N+1.0) );

    /** 
	 * the initial guess: 
	 *		x_{j}^{0} = (sigma_{j} + sigma_{j+1}) / 2, 1\leq j\leq (N-1);
	 */
    numBlocks = (NN + blockSize - 1) / blockSize;
    kernel_obt_LGL_x0 <<<numBlocks, blockSize>>> (x0.val, sigma.val, NN);

    /* Newton method; */
    double res = 1.0;
	double TOL = 10*EPS;		// error tolerance for stopping iteration;
    while ( res >= TOL )
	{
        /* obtain the Legendre polynomial and its first-order derivative; */
		fn_obt_first_deri_Leg_poly (x0, y, dy, N);
        /* update; */
		res = 0.0;
        kernel_obt_LGL_gradient <<<numBlocks, blockSize>>> ( x0.val, y.val, dy.val, gradient.val, N );
        res = fn_Dtvec_max ( gradient );
    }

    kernel_obt_LGL_point_and_weight <<<numBlocks, blockSize>>> ( x.val, w.val, x0.val, y.val, N );


    /* memory deallocation; */
    fn_tvec_free_g ( sigma );
    fn_tvec_free_g ( x0 );
    fn_tvec_free_g ( y );
    fn_tvec_free_g ( dy );
    fn_tvec_free_g ( gradient );
}

/**
 * \brief    CUDA kernel: Compute interior Legendre-Gauss-Lobatto (LGL) nodes and weights.
 *
 * This kernel sets the interior LGL nodes and their corresponding weights
 * based on the results of the Newton iteration and the computed Legendre polynomial values.
 * The boundary nodes and weights are set separately.
 *
 * \param    x      Output array for LGL nodes
 * \param    w      Output array for LGL weights
 * \param    x0     Input array of interior node positions (from Newton iteration)
 * \param    y      Input array of Legendre polynomial values at x0
 * \param    N      Number of intervals (N+1 total nodes)
 */
__global__ void kernel_obt_LGL_point_and_weight (   double *x,
                                                    double *w,
                                                    double *x0,
                                                    double *y,
                                                    int     N )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i>=1 && i < N )
    {
        x[i] = x0[i-1];
        w[i] = w[0] / (y[i-1]*y[i-1]);
    }
}

/**
 * \brief    CUDA kernel: Update interior LGL nodes using Newton's method and compute their gradients.
 *
 * This kernel computes the Newton step (gradient) for each interior Legendre-Gauss-Lobatto (LGL) node
 * and updates the node positions accordingly. It is used in the iterative process to find the roots
 * of the derivative of the Legendre polynomial (i.e., the interior LGL nodes).
 *
 * \param    x0        Input/output array of interior node positions (updated in place)
 * \param    y         Input array of Legendre polynomial values at x0
 * \param    dy        Input array of derivatives of Legendre polynomial at x0
 * \param    gradient  Output array for the computed Newton step for each node
 * \param    N         Number of intervals (N+1 total nodes)
 */
__global__ void kernel_obt_LGL_gradient (	double*		x0,
                                            double*		y,
                                            double*		dy,
                                            double*		gradient,
                                            int			N )
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ( i < N-1 )
    {
        gradient[i] = (1.0-x0[i]*x0[i])*dy[i] / (2.0*x0[i]*dy[i] - N*(N+1.0)*y[i]);
        x0[i] -= gradient[i];
    }
}



/**
 * \brief	obtain the Legendre polynomial and its first-order derivative; 
 *			see page 94, 95;
 *
 *  \param	x		internal count, Mx-1;
 *	\param	y		the Legendre polynomial about x;
 *	\param	dy		the first-order derivative of the Legendre polynomial about x;
 *	\param	n		the degree of the Legendre polynomial;
 */
void fn_obt_first_deri_Leg_poly		(	tvec<double>	x,
										tvec<double>	y, 
										tvec<double>	dy, 
											int			n )
{
    /* nn: internal count, length of x0, y, dy */
    int nn = n-1;

    if ( n == 0)
    {
        fn_Dtvec_setValue (y, 1.0);
        fn_Dtvec_setValue (dy, 0.0);
    }
    else if ( n == 1)
    {
        checkCudaErrors(cudaMemcpy(y.val, x.val, sizeof(double)*nn, cudaMemcpyDeviceToDevice));
        fn_Dtvec_setValue (dy, 1.0);
    }
    else
    {
        int blockSize = 256;
        int numBlocks = (nn + blockSize - 1) / blockSize;
        kernel_obt_first_deri_Leg_poly <<<numBlocks, blockSize>>> ( x.val, y.val, dy.val, n );
    }
}

/**
 * \brief    CUDA kernel: Compute Legendre polynomials and their first derivatives at given points.
 *
 * This kernel evaluates the Legendre polynomial of degree n and its first derivative
 * at each point in the input array x, using the three-term recurrence relation.
 *
 * \param    x   Input array of node coordinates
 * \param    y   Output array for Legendre polynomial values at x
 * \param    dy  Output array for first derivatives of Legendre polynomial at x
 * \param    n   Degree of the Legendre polynomial
 */
__global__ void kernel_obt_first_deri_Leg_poly ( double *x, double *y, double *dy, int n )
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if ( i < n-1)
    {
        double L0, L1, L2;
		double dL0, dL1, dL2;
        L0 = 1.0, L1 = x[i], L2 = 0.0;		    // L_{0}(x) = 1, L_{1}(x) = x;
		dL0 = 0.0, dL1 = 1.0, dL2 = 0.0;		// L_{0}'(x) = 0, L_{1}'(x) = 1;
        for (int k = 1; k < n; k++)
        {
            /**
             * three-term recurrence relation;
             * (k+1)L_{k+1}(x) = (2k+1)x L_{k}(x) - k L_{k-1}(x), k = 1,2,...
             */
            L2 = ( (2*k+1)*x[i]*L1 - k*L0 ) / (k+1);
            /* L_{n+1}'(x) = L_{n-1}'(x) + (2n+1)L_{n}(x), n = 1,2,... */
            dL2 = dL0 + (2*k+1)*L1;
            L0 = L1, L1 = L2, dL0 = dL1, dL1 = dL2;
        }
        y[i] = L2, dy[i] = dL2;
    }
}



/**
 * \brief    CUDA kernel: Compute the initial guess for interior LGL nodes.
 *
 * This kernel calculates the initial guess for the interior Legendre-Gauss-Lobatto (LGL) nodes
 * by averaging adjacent values in the sigma array, as part of the LGL node generation process.
 *
 * \param    x0     Output array for initial guesses of interior LGL nodes
 * \param    sigma  Input array of sigma values (used for initial guess computation)
 * \param    NN     Number of interior nodes (length of x0 and sigma-1)
 */
__global__ void kernel_obt_LGL_x0 (double *x0, double *sigma, int NN)
{
    int j = threadIdx.x + blockIdx.x * blockDim.x;
    if ( j < NN )
    {
        x0[j] = 0.5*(sigma[j] + sigma[j+1]);
    }
}

/**
 * \brief    CUDA kernel: Set a specific element of an array to a given value.
 *
 * This kernel assigns the specified value to the element at the given position in the array x.
 * Typically used for setting boundary or special values in device arrays.
 *
 * \param    x      Input/output array (on device)
 * \param    pos    Index of the element to set
 * \param    value  Value to assign to x[pos]
 */
__global__ void kernel_PosiSetValue (double *x, int pos, double value)
{
    x[pos] = value;
}


/**
 * \brief    CUDA kernel: Compute the initial sigma values for LGL node estimation.
 *
 * This kernel calculates the sigma values used as part of the initial guess for the interior
 * Legendre-Gauss-Lobatto (LGL) nodes, based on a trigonometric formula involving theta_k.
 *
 * \param    sigma  Output array for computed sigma values
 * \param    N      Number of sigma values to compute
 */
__global__ void kernel_obt_sigma (double *sigma,   int N)
{
    int k = threadIdx.x + blockIdx.x * blockDim.x;
    if ( k < N )
    {
        /* theta_{k} = (4k-1)/(4N+2) * pi; */
        double theta = (4.0*(k+1.0)-1.0) /  (4.0*N+2.0) * PI;
        /* sigma_{k} = [ 1 - (N-1)/(8N^3) - (39-28/sin^2\theta_{k})/(384N^4) ] * cos\theta_{k}; */
		sigma[k] = 1.0 - (N-1.0)/8.0/pow(N,3);
		sigma[k] -= (39.0-28.0/pow(sin(theta),2)) /384.0/pow(N,4);
	   	sigma[k] *= -cos(theta);
    }
}



/**
 * \brief	Allocation memory for calculating general Jacobi polynomials;
 */
void fn_GJP_memory_allocation (stu_GJP_var *sGJPv)
{
	/* load parameters; */
	int	xlen = sGJPv->xlen;
	int nd	 = sGJPv->nd;
    int ele  = xlen * nd;

	/* Initialization; */
	sGJPv->x	= fn_tvec_init_g <double> ( xlen );
	sGJPv->w	= fn_tvec_init_g <double> ( xlen );
	sGJPv->d0JJ = fn_tvec_init_g <double> ( ele );
    sGJPv->d0JJ.row = xlen; sGJPv->d0JJ.col = nd;
	sGJPv->d1JJ = fn_tvec_init_g <double> ( ele );
	sGJPv->d2JJ = fn_tvec_init_g <double> ( ele );

    sGJPv->w_Z 	    = fn_tvec_init_g <cufftDoubleComplex> ( ele );
    sGJPv->d0JJ_Z   = fn_tvec_init_g <cufftDoubleComplex> ( ele );
	sGJPv->d2JJ_Z   = fn_tvec_init_g <cufftDoubleComplex> ( ele );
    sGJPv->d0JJw_Z  = fn_tvec_init_g <cufftDoubleComplex> ( ele );
    
    if ( strcmp(model_type, "LP") ==  0 )
	{
        sGJPv->d3JJ     = fn_tvec_init_g <double> ( ele );
        sGJPv->d4JJ     = fn_tvec_init_g <double> ( ele );
        sGJPv->d4JJ_Z   = fn_tvec_init_g <cufftDoubleComplex> ( ele );
    }

    checkCudaErrors(cublasCreate_v2(&sGJPv->cuBlasHandle));
    checkCudaErrors(cusparseCreate(&sGJPv->cuSparseHandle));
}