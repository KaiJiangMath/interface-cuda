/*! \file	ProjFourGJP.cpp
 *
 * \brief	project rhoCplx to the space of general Jacobi polynomials (GJPs);
 *			introduce polynomials to make boundaries homogeneous;
 *
 */

#include "Data.h"
#include "Head.h"
#include "DataOperators.h"
#include "Mytimer.h"
#include "Functs.h"

/**
 * \brief	Initialization and preparation;
 *			introduce polynomials to make boundaries homogeous;
 *			project to GJPs;
 *
 * \param	sbulkparam:		the structure body for bulk phases;
 * \param	ssysparam:		the structure body for the interface system;
 *
 */
void fn_project_Fourier_GJP (	stu_bulk_param		*sbulkparam,
								stu_system_param	*ssysparam )
{
	printf(" <========== Project to GJP space ==========> \n\n");
    checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

	/* memory allocation; */
	fn_sbndv_memory_allocation(sbulkparam, ssysparam->sGJPv);

    /* obtain polynomials to deal with inhomogeneous boundary conditions; */
	fn_obt_poly_homo_bnd ( sbulkparam, ssysparam->sGJPv );

    /* projection original space to GJP; */
	fn_project_GJP (sbulkparam, ssysparam->sGJPv);

    if ( sbulkparam->isSave )
    {
        /* bulk_density with uniform x points calculated by Fourier coefficients (bulk_rhoCplx) */
        fn_disp_bulk_xUniform_density (sbulkparam, ssysparam);
        /* bulk_density with Legendre-Gauss x points calculated by Fourier coefficients (bulk_rhoCplx) */
        fn_disp_bulk_xLG_density      (sbulkparam, ssysparam);
        /* bulk_density in GJP space with Legendre-Gauss x points calculated by (Ju+p) */
        fn_disp_bulk_GJP_density      (sbulkparam, ssysparam);
        char saveStr[FILELEN];
        sprintf(saveStr, "bulk%d_d0bnd.dat",sbulkparam->sflag);
        fn_Ztvec_save ( sbulkparam->sbndv->d0bnd, saveStr );
        sprintf(saveStr, "bulk%d_rhoJCplx.dat",sbulkparam->sflag);
        fn_Ztvec_save ( sbulkparam->sbndv->rhoJCplx, saveStr );
    }

    checkCudaErrors( cudaDeviceSynchronize() );
    timer.pause();
	printf("\n\t ***** time cost of projection to GJPs: %f seconds *****\n\n", 
			timer.get_current_time());

}


/**
 * \brief	project rhoCplx onto the GJP space;
 *			rhoCplx: has contained the translation operator;
 *
 * \param	sbulkparam:		structure body for bulk phases;
 * \param	sGJPv:			structure body for GJP;
 */
void fn_project_GJP (stu_bulk_param		*sbulkparam,
						stu_GJP_var		*sGJPv)
{
    int nd		 = sbulkparam->sbndv->nd; 
	int xlen	 = sbulkparam->sbndv->xlen;
	int	cplxDofs = sbulkparam->sbndv->cplxDofs;
    int dimPhy   = sbulkparam->dimPhy;
    int Four_num = sbulkparam->Four_num;

    /* rho on the GJP space; */
	int len = nd * cplxDofs;
    int bndlen = xlen*cplxDofs;
	

    /* xInterp: \hat{\phi}(x,k) */
    tvec<cufftDoubleComplex> RPBkxCplx  = fn_tvec_init_g <cufftDoubleComplex> ( bndlen );
    tvec<cufftDoubleComplex> xInterp    = fn_tvec_init_g <cufftDoubleComplex> ( bndlen );
    int blockSize = 256;
    int numBlocks = (bndlen + blockSize - 1) / blockSize;
    kernel_obt_RPBkxCplx <<<numBlocks, blockSize>>> ( RPBkxCplx.val, 
                                                      sbulkparam->sfftv->projPlane.val,
                                                      sGJPv->x.val, 
                                                      xlen,
                                                      cplxDofs, 
                                                      dimPhy );
    checkCudaErrors( cublasZdgmm( sbulkparam->sbndv->cuBlasHandle, CUBLAS_SIDE_LEFT, cplxDofs, xlen, 
								    RPBkxCplx.val, cplxDofs, sbulkparam->sfftv->rhoCplx.val, 1, xInterp.val, cplxDofs) );
    
    /* Ju = -d0bnd + xInterp */
    cuDoubleComplex alpha = {-1.0, 0.0};
    cuDoubleComplex beta  = {0.0, 0.0};
	checkCudaErrors( cublasZaxpy( sbulkparam->sbndv->cuBlasHandle, bndlen, &alpha, sbulkparam->sbndv->d0bnd.val, 1, xInterp.val, 1) );

    /* rhs = [J,Ju] = d0JJ.' * diag(w) * Ju */
    tvec<cufftDoubleComplex> rhs    = fn_tvec_init_g <cufftDoubleComplex> ( len );
    tvec<cufftDoubleComplex> rslt   = fn_tvec_init_g <cufftDoubleComplex> ( len );
    alpha.x = 1.0;
    checkCudaErrors( cublasZgemm(  sbulkparam->sbndv->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_T, nd, cplxDofs, xlen,
								&alpha, sGJPv->d0JJw_Z.val, nd, xInterp.val, cplxDofs, &beta, rhs.val, nd) );

    /*------------------------------*/
    /*       Cholesky Solver        */
    /*------------------------------*/
    cusparseMatDescr_t descrA;
    checkCudaErrors( cusparseCreateMatDescr(&descrA) );
    checkCudaErrors( cusparseSetMatType(descrA, CUSPARSE_MATRIX_TYPE_GENERAL) );
    checkCudaErrors( cusparseSetMatIndexBase(descrA, CUSPARSE_INDEX_BASE_ZERO) );

    tCSRmat<double> G0innd0JJ   = fn_tCSRmat_init_g <double> ( len, len, cplxDofs*sGJPv->innSMatd0JJ.nnz );
	numBlocks = (cplxDofs - 1) / blockSize + 1;
	kernel_diag_CSRmat <<<numBlocks, blockSize>>> (	sGJPv->innSMatd0JJ.IA,
													sGJPv->innSMatd0JJ.JA,	
													sGJPv->innSMatd0JJ.val,
													G0innd0JJ.IA,
													G0innd0JJ.JA,
													G0innd0JJ.val,
													nd, nd, sGJPv->innSMatd0JJ.nnz,
													cplxDofs);
    tvec<cufftDoubleComplex> G0innd0JJ_Z = fn_tvec_init_g <cufftDoubleComplex> ( G0innd0JJ.nnz );
    numBlocks = (G0innd0JJ.nnz + blockSize - 1) / blockSize;
    kernel_tvec_D2Z <<<numBlocks, blockSize>>> (G0innd0JJ.val, G0innd0JJ_Z.val, G0innd0JJ.nnz);

    /* Batched small-scale solver */
	// fn_cusolverSpZcsrlsvcholsvBatched ( G0innd0JJ_Z, G0innd0JJ, rhs, rslt, descrA,
	// 									sbulkparam->sbndv->cuSolverHandle, nd, cplxDofs, sGJPv->innSMatd0JJ.nnz );

    int singularity;
    checkCudaErrors( cusolverSpZcsrlsvchol( sbulkparam->sbndv->cuSolverHandle, 
                                            len, G0innd0JJ.nnz, 
                                            descrA, 
                                            G0innd0JJ_Z.val, G0innd0JJ.IA, G0innd0JJ.JA,
                                            rhs.val,
                                            1e-6,     
                                            0,        
                                            rslt.val, 
                                            &singularity) );
    /* ------------ Cholesky Solver ---------------- */

    checkCudaErrors( cublasZgeam(   sbulkparam->sbndv->cuBlasHandle, CUBLAS_OP_T, CUBLAS_OP_N, cplxDofs, nd,
								    &alpha, rslt.val, nd, 
								    &beta,  rslt.val, cplxDofs, sbulkparam->sbndv->rhoJCplx.val, cplxDofs) );

    fn_tvec_free_g <cufftDoubleComplex> ( xInterp );
    fn_tvec_free_g <cufftDoubleComplex> ( RPBkxCplx );
    fn_tvec_free_g <cufftDoubleComplex> ( rhs );
    fn_tvec_free_g <cufftDoubleComplex> ( rslt );
    fn_tvec_free_g <cufftDoubleComplex> ( G0innd0JJ_Z );
    fn_tCSRmat_free_g 	<double> 		( G0innd0JJ );

    checkCudaErrors( cusparseDestroyMatDescr(descrA) );
}



/**
 * \brief    CUDA kernel: Compute complex exponentials for projection plane basis.
 *
 * This kernel fills the RPBkxCplx array with complex values of the form exp(i * projPlane[j*dimPhy + 0] * x[i]),
 * where the real part is cos(tmp) and the imaginary part is sin(tmp). It is used to construct the
 * projection plane basis functions for each node and degree of freedom.
 *
 * \param    RPBkxCplx   Output array for complex values (on device)
 * \param    projPlane   Input array containing projection plane parameters
 * \param    x           Input array of node coordinates
 * \param    xlen        Number of nodes
 * \param    cplxDofs    Number of complex degrees of freedom
 * \param    dimPhy      Physical dimension (stride in projPlane)
 */
__global__ void kernel_obt_RPBkxCplx ( cufftDoubleComplex   *RPBkxCplx, 
                                        double              *projPlane,
                                        double              *x,
                                        int                 xlen,            
                                        int                 cplxDofs,
                                        int                 dimPhy )
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if ( idx < xlen*cplxDofs )
    {
        int i = idx / cplxDofs;
        int j = idx % cplxDofs;
        double tmp = projPlane[j*dimPhy + 0] * x[i];
        RPBkxCplx[idx].x = cos( tmp );
        RPBkxCplx[idx].y = sin( tmp );
    }
}


/**
 * \brief	deal with the inhomogeneous boundary conditions;
 *			introduce polynomial to make boundary conditions homogeneous;
 *
 * \param	sbulkparam:		structure body for bulk phases;
 * \param	sGJPv:			structure body for GJP;
 * \param	bndlr;			cvector (also structure body variable);
 * \param	order;			the order of derivative;
 */
void fn_obt_poly_homo_bnd	(	stu_bulk_param			    *sbulkparam,
								stu_GJP_var				    *sGJPv )
{
    int nd		 = sbulkparam->sbndv->nd; 
	int xlen	 = sbulkparam->sbndv->xlen;
	int	cplxDofs = sbulkparam->sbndv->cplxDofs;
	double L	 = sbulkparam->sbndv->x_range;
 
    tvec<cufftDoubleComplex> RPBkCplx        = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
    tvec<cufftDoubleComplex> RPBkxCplxL      = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
    tvec<cufftDoubleComplex> RPBkxCplxR      = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
    tvec<cufftDoubleComplex> rhoRPBkxCplxL0  = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
    tvec<cufftDoubleComplex> rhoRPBkxCplxR0  = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
    tvec<cufftDoubleComplex> rhoRPBkxCplxL1  = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
    tvec<cufftDoubleComplex> rhoRPBkxCplxR1  = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
    
    int blockSize = 256;
    int numBlocks = (cplxDofs + blockSize - 1) / blockSize;
    kernel_obt_RPBkCplx <<<numBlocks, blockSize>>>  ( RPBkCplx.val, sbulkparam->sfftv->projPlane.val,
                                                     cplxDofs, sbulkparam->dimPhy );
    kernel_obt_RPBkLCplx <<<numBlocks, blockSize>>> ( RPBkxCplxL.val, sbulkparam->sfftv->projPlane.val, -1.0*L,
                                                      cplxDofs, sbulkparam->dimPhy );
    kernel_obt_RPBkLCplx <<<numBlocks, blockSize>>> ( RPBkxCplxR.val, sbulkparam->sfftv->projPlane.val, L,
                                                      cplxDofs, sbulkparam->dimPhy );

    checkCudaErrors( cublasZdgmm( sbulkparam->sbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, 1, cplxDofs, 
								sbulkparam->sfftv->rhoCplx.val, 1, RPBkxCplxL.val, 1, rhoRPBkxCplxL0.val, 1 ) );
    checkCudaErrors( cublasZdgmm( sbulkparam->sbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, 1, cplxDofs, 
								sbulkparam->sfftv->rhoCplx.val, 1, RPBkxCplxR.val, 1, rhoRPBkxCplxR0.val, 1 ) );
    checkCudaErrors( cublasZdgmm( sbulkparam->sbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, 1, cplxDofs, 
								RPBkCplx.val, 1, rhoRPBkxCplxL0.val, 1, rhoRPBkxCplxL1.val, 1 ) );
    checkCudaErrors( cublasZdgmm( sbulkparam->sbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, 1, cplxDofs, 
								RPBkCplx.val, 1, rhoRPBkxCplxR0.val, 1, rhoRPBkxCplxR1.val, 1 ) );

    tvec<cufftDoubleComplex> C0     = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
    tvec<cufftDoubleComplex> C1     = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
    tvec<cufftDoubleComplex> C2     = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
    tvec<cufftDoubleComplex> C3     = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );

    if ( strcmp(model_type, "LB") == 0 )
    {
        double f1_coeff, f2_coeff, f3_coeff, f4_coeff;
        f1_coeff = 0.5; f2_coeff = 0.5; f3_coeff = L/4.0; f4_coeff = -1.0*L/4.0;  
        kernel_obt_poly_bnd_coeff_LB <<<numBlocks, blockSize>>>  ( C0.val, 
                                                                rhoRPBkxCplxL0.val, rhoRPBkxCplxR0.val,
                                                                rhoRPBkxCplxL1.val, rhoRPBkxCplxR1.val,
                                                                cplxDofs, L, f1_coeff, f2_coeff, f3_coeff, f4_coeff );
        f1_coeff = -3.0/(4.0*L); f2_coeff = 3.0/(4.0*L); f3_coeff = -1.0/4.0; f4_coeff = -1.0/4.0; 
        kernel_obt_poly_bnd_coeff_LB <<<numBlocks, blockSize>>>  ( C1.val, 
                                                                rhoRPBkxCplxL0.val, rhoRPBkxCplxR0.val,
                                                                rhoRPBkxCplxL1.val, rhoRPBkxCplxR1.val,
                                                                cplxDofs, L, f1_coeff, f2_coeff, f3_coeff, f4_coeff );
        f1_coeff = 0.0; f2_coeff = 0.0; f3_coeff = -1.0/(4.0*L); f4_coeff = 1.0/(4.0*L); 
        kernel_obt_poly_bnd_coeff_LB <<<numBlocks, blockSize>>>  ( C2.val, 
                                                                rhoRPBkxCplxL0.val, rhoRPBkxCplxR0.val,
                                                                rhoRPBkxCplxL1.val, rhoRPBkxCplxR1.val,
                                                                cplxDofs, L, f1_coeff, f2_coeff, f3_coeff, f4_coeff );
        f1_coeff = 1.0/(4.0*pow(L,3)); f2_coeff = -1.0/(4.0*pow(L,3)); f3_coeff = 1.0/(4.0*pow(L,2)); f4_coeff = 1.0/(4.0*pow(L,2)); 
        kernel_obt_poly_bnd_coeff_LB <<<numBlocks, blockSize>>>  ( C3.val, 
                                                                rhoRPBkxCplxL0.val, rhoRPBkxCplxR0.val,
                                                                rhoRPBkxCplxL1.val, rhoRPBkxCplxR1.val,
                                                                cplxDofs, L, f1_coeff, f2_coeff, f3_coeff, f4_coeff );

        numBlocks = (xlen*cplxDofs + blockSize - 1) / blockSize;
        kernel_obt_bulk_dsbnd_LB <<<numBlocks, blockSize>>> ( sbulkparam->sbndv->d0bnd.val, sGJPv->x.val, 
                                                    C3.val, C2.val, C1.val, C0.val, xlen, cplxDofs, 0 );
        kernel_obt_bulk_dsbnd_LB <<<numBlocks, blockSize>>> ( sbulkparam->sbndv->d1bnd.val, sGJPv->x.val, 
                                                    C3.val, C2.val, C1.val, C0.val, xlen, cplxDofs, 1 );
        kernel_obt_bulk_dsbnd_LB <<<numBlocks, blockSize>>> ( sbulkparam->sbndv->d2bnd.val, sGJPv->x.val, 
                                                    C3.val, C2.val, C1.val, C0.val, xlen, cplxDofs, 2 );
    }
    else if  ( strcmp(model_type, "LP") == 0 )
    {
        tvec<cufftDoubleComplex> rhoRPBkxCplxL2  = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
        tvec<cufftDoubleComplex> rhoRPBkxCplxR2  = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
        tvec<cufftDoubleComplex> rhoRPBkxCplxL3  = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
        tvec<cufftDoubleComplex> rhoRPBkxCplxR3  = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );

        checkCudaErrors( cublasZdgmm( sbulkparam->sbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, 1, cplxDofs, 
								RPBkCplx.val, 1, rhoRPBkxCplxL1.val, 1, rhoRPBkxCplxL2.val, 1 ) );
        checkCudaErrors( cublasZdgmm( sbulkparam->sbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, 1, cplxDofs, 
								RPBkCplx.val, 1, rhoRPBkxCplxR1.val, 1, rhoRPBkxCplxR2.val, 1 ) );                        
        checkCudaErrors( cublasZdgmm( sbulkparam->sbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, 1, cplxDofs, 
								RPBkCplx.val, 1, rhoRPBkxCplxL2.val, 1, rhoRPBkxCplxL3.val, 1 ) );
        checkCudaErrors( cublasZdgmm( sbulkparam->sbndv->cuBlasHandle, CUBLAS_SIDE_RIGHT, 1, cplxDofs, 
								RPBkCplx.val, 1, rhoRPBkxCplxR2.val, 1, rhoRPBkxCplxR3.val, 1 ) );
        
        tvec<cufftDoubleComplex> C4     = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
        tvec<cufftDoubleComplex> C5     = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
        tvec<cufftDoubleComplex> C6     = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );
        tvec<cufftDoubleComplex> C7     = fn_tvec_init_g <cufftDoubleComplex> ( cplxDofs );

        double f0, f1, f2, f3, f4, f5, f6, f7;
        f0 = 0.5;   f1 = 0.5;   f2 = 11.0*L/32.0;   f3 = -11.0*L/32.0;
        f4 = 3.0*pow(L,2)/32.0;   f5 = 3.0*pow(L,2)/32.0;   f6 = pow(L,3)/96.0;   f7 = -1.0*pow(L,3)/96.0;
        kernel_obt_poly_bnd_coeff_LP <<<numBlocks, blockSize>>>  ( C0.val, 
                                                                    rhoRPBkxCplxL0.val, rhoRPBkxCplxR0.val,
                                                                    rhoRPBkxCplxL1.val, rhoRPBkxCplxR1.val,
                                                                    rhoRPBkxCplxL2.val, rhoRPBkxCplxR2.val,
                                                                    rhoRPBkxCplxL3.val, rhoRPBkxCplxR3.val,
                                                                    cplxDofs, L, f0, f1, f2, f3, f4, f5, f6, f7 );

        f0 = -35.0/(32.0*L);   f1 = 35.0/(32.0*L);   f2 = -19.0/32.0;   f3 = -19.0/32.0;
        f4 = -L/8.0;   f5 = L/8.0;   f6 = -pow(L,2)/96.0;   f7 = -pow(L,2)/96.0;
        kernel_obt_poly_bnd_coeff_LP <<<numBlocks, blockSize>>>  ( C1.val, 
                                                                    rhoRPBkxCplxL0.val, rhoRPBkxCplxR0.val,
                                                                    rhoRPBkxCplxL1.val, rhoRPBkxCplxR1.val,
                                                                    rhoRPBkxCplxL2.val, rhoRPBkxCplxR2.val,
                                                                    rhoRPBkxCplxL3.val, rhoRPBkxCplxR3.val,
                                                                    cplxDofs, L, f0, f1, f2, f3, f4, f5, f6, f7 );

        f0 = 0.0;   f1 = 0.0;   f2 = -15.0/(32.0*L);   f3 = 15.0/(32.0*L);
        f4 = -7.0/32.0;   f5 = -7.0/32.0;   f6 = -L/32.0;   f7 = L/32.0;
        kernel_obt_poly_bnd_coeff_LP <<<numBlocks, blockSize>>>  ( C2.val, 
                                                                    rhoRPBkxCplxL0.val, rhoRPBkxCplxR0.val,
                                                                    rhoRPBkxCplxL1.val, rhoRPBkxCplxR1.val,
                                                                    rhoRPBkxCplxL2.val, rhoRPBkxCplxR2.val,
                                                                    rhoRPBkxCplxL3.val, rhoRPBkxCplxR3.val,
                                                                    cplxDofs, L, f0, f1, f2, f3, f4, f5, f6, f7 );
        
        f0 = 35.0/(32.0*pow(L,3));   f1 = -35.0/(32.0*pow(L,3));   f2 = 35.0/(32.0*pow(L,2));   f3 = 35.0/(32.0*pow(L,2));
        f4 = 5.0/(16.0*L);   f5 = -5.0/(16.0*L);   f6 = 1.0/32.0;   f7 = 1.0/32.0;
        kernel_obt_poly_bnd_coeff_LP <<<numBlocks, blockSize>>>  ( C3.val, 
                                                                    rhoRPBkxCplxL0.val, rhoRPBkxCplxR0.val,
                                                                    rhoRPBkxCplxL1.val, rhoRPBkxCplxR1.val,
                                                                    rhoRPBkxCplxL2.val, rhoRPBkxCplxR2.val,
                                                                    rhoRPBkxCplxL3.val, rhoRPBkxCplxR3.val,
                                                                    cplxDofs, L, f0, f1, f2, f3, f4, f5, f6, f7 );

        f0 = 0.0;   f1 = 0.0;   f2 = 5.0/(32.0*pow(L,3));   f3 = -5.0/(32.0*pow(L,3));
        f4 = 5.0/(32.0*pow(L,2));   f5 = 5.0/(32.0*pow(L,2));   f6 = 1.0/(32.0*L);   f7 = -1.0/(32.0*L);
        kernel_obt_poly_bnd_coeff_LP <<<numBlocks, blockSize>>>  ( C4.val, 
                                                                    rhoRPBkxCplxL0.val, rhoRPBkxCplxR0.val,
                                                                    rhoRPBkxCplxL1.val, rhoRPBkxCplxR1.val,
                                                                    rhoRPBkxCplxL2.val, rhoRPBkxCplxR2.val,
                                                                    rhoRPBkxCplxL3.val, rhoRPBkxCplxR3.val,
                                                                    cplxDofs, L, f0, f1, f2, f3, f4, f5, f6, f7 );

        f0 = -21.0/(32.0*pow(L,5));   f1 = 21.0/(32.0*pow(L,5));   f2 = -21.0/(32.0*pow(L,4));   f3 = -21.0/(32.0*pow(L,4));
        f4 = -1.0/(4.0*pow(L,3));   f5 = 1.0/(4.0*pow(L,3));   f6 = -1.0/(32.0*pow(L,2));   f7 = -1.0/(32.0*pow(L,2));
        kernel_obt_poly_bnd_coeff_LP <<<numBlocks, blockSize>>>  ( C5.val, 
                                                                    rhoRPBkxCplxL0.val, rhoRPBkxCplxR0.val,
                                                                    rhoRPBkxCplxL1.val, rhoRPBkxCplxR1.val,
                                                                    rhoRPBkxCplxL2.val, rhoRPBkxCplxR2.val,
                                                                    rhoRPBkxCplxL3.val, rhoRPBkxCplxR3.val,
                                                                    cplxDofs, L, f0, f1, f2, f3, f4, f5, f6, f7 );

        f0 = 0.0;   f1 = 0.0;   f2 = -1.0/(32.0*pow(L,5));   f3 = 1.0/(32.0*pow(L,5));
        f4 = -1.0/(32.0*pow(L,4));   f5 = -1.0/(32.0*pow(L,4));   f6 = -1.0/(96.0*pow(L,3));   f7 = 1.0/(96.0*pow(L,3));
        kernel_obt_poly_bnd_coeff_LP <<<numBlocks, blockSize>>>  ( C6.val, 
                                                                    rhoRPBkxCplxL0.val, rhoRPBkxCplxR0.val,
                                                                    rhoRPBkxCplxL1.val, rhoRPBkxCplxR1.val,
                                                                    rhoRPBkxCplxL2.val, rhoRPBkxCplxR2.val,
                                                                    rhoRPBkxCplxL3.val, rhoRPBkxCplxR3.val,
                                                                    cplxDofs, L, f0, f1, f2, f3, f4, f5, f6, f7 );

        f0 = 5.0/(32.0*pow(L,7));   f1 = -5.0/(32.0*pow(L,7));   f2 = 5.0/(32.0*pow(L,6));   f3 = 5.0/(32.0*pow(L,6));
        f4 = 1.0/(16.0*pow(L,5));   f5 = -1.0/(16.0*pow(L,5));   f6 = 1.0/(96.0*pow(L,4));   f7 = 1.0/(96.0*pow(L,4));
        kernel_obt_poly_bnd_coeff_LP <<<numBlocks, blockSize>>>  ( C7.val, 
                                                                    rhoRPBkxCplxL0.val, rhoRPBkxCplxR0.val,
                                                                    rhoRPBkxCplxL1.val, rhoRPBkxCplxR1.val,
                                                                    rhoRPBkxCplxL2.val, rhoRPBkxCplxR2.val,
                                                                    rhoRPBkxCplxL3.val, rhoRPBkxCplxR3.val,
                                                                    cplxDofs, L, f0, f1, f2, f3, f4, f5, f6, f7 );

        numBlocks = (xlen*cplxDofs + blockSize - 1) / blockSize;
        kernel_obt_bulk_dsbnd_LP <<<numBlocks, blockSize>>> ( sbulkparam->sbndv->d0bnd.val, sGJPv->x.val, 
                                                                C7.val, C6.val, C5.val, C4.val,
                                                                C3.val, C2.val, C1.val, C0.val, 
                                                                xlen, cplxDofs, 0 );
        kernel_obt_bulk_dsbnd_LP <<<numBlocks, blockSize>>> ( sbulkparam->sbndv->d1bnd.val, sGJPv->x.val, 
                                                                C7.val, C6.val, C5.val, C4.val,
                                                                C3.val, C2.val, C1.val, C0.val,
                                                                xlen, cplxDofs, 1 );
        kernel_obt_bulk_dsbnd_LP <<<numBlocks, blockSize>>> ( sbulkparam->sbndv->d2bnd.val, sGJPv->x.val, 
                                                                C7.val, C6.val, C5.val, C4.val,
                                                                C3.val, C2.val, C1.val, C0.val,
                                                                xlen, cplxDofs, 2 );
        kernel_obt_bulk_dsbnd_LP <<<numBlocks, blockSize>>> ( sbulkparam->sbndv->d3bnd.val, sGJPv->x.val, 
                                                                C7.val, C6.val, C5.val, C4.val,
                                                                C3.val, C2.val, C1.val, C0.val,
                                                                xlen, cplxDofs, 3 );
        kernel_obt_bulk_dsbnd_LP <<<numBlocks, blockSize>>> ( sbulkparam->sbndv->d4bnd.val, sGJPv->x.val, 
                                                                C7.val, C6.val, C5.val, C4.val,
                                                                C3.val, C2.val, C1.val, C0.val,
                                                                xlen, cplxDofs, 4 );
        kernel_obt_bulk_dsbnd_LP <<<numBlocks, blockSize>>> ( sbulkparam->sbndv->d5bnd.val, sGJPv->x.val, 
                                                                C7.val, C6.val, C5.val, C4.val,
                                                                C3.val, C2.val, C1.val, C0.val,
                                                                xlen, cplxDofs, 5 );
        kernel_obt_bulk_dsbnd_LP <<<numBlocks, blockSize>>> ( sbulkparam->sbndv->d6bnd.val, sGJPv->x.val, 
                                                                C7.val, C6.val, C5.val, C4.val,
                                                                C3.val, C2.val, C1.val, C0.val,
                                                                xlen, cplxDofs, 6 );

        fn_tvec_free_g <cufftDoubleComplex> ( rhoRPBkxCplxL2 );
        fn_tvec_free_g <cufftDoubleComplex> ( rhoRPBkxCplxR2 );
        fn_tvec_free_g <cufftDoubleComplex> ( rhoRPBkxCplxL3 );
        fn_tvec_free_g <cufftDoubleComplex> ( rhoRPBkxCplxR3 );
        fn_tvec_free_g <cufftDoubleComplex> ( C4 );
        fn_tvec_free_g <cufftDoubleComplex> ( C5 );
        fn_tvec_free_g <cufftDoubleComplex> ( C6 );
        fn_tvec_free_g <cufftDoubleComplex> ( C7 );

    }
    else
	{
		printf("Error use 'fn_obt_poly_homo_bnd'\n");
		printf("'model_type' %s out of consideration.\n", model_type);
	}


    fn_tvec_free_g <cufftDoubleComplex> ( RPBkCplx );
    fn_tvec_free_g <cufftDoubleComplex> ( RPBkxCplxL );
    fn_tvec_free_g <cufftDoubleComplex> ( RPBkxCplxR );
    fn_tvec_free_g <cufftDoubleComplex> ( rhoRPBkxCplxL0 );
    fn_tvec_free_g <cufftDoubleComplex> ( rhoRPBkxCplxR0 );
    fn_tvec_free_g <cufftDoubleComplex> ( rhoRPBkxCplxL1 );
    fn_tvec_free_g <cufftDoubleComplex> ( rhoRPBkxCplxR1 );
    fn_tvec_free_g <cufftDoubleComplex> ( C0 );
    fn_tvec_free_g <cufftDoubleComplex> ( C1 );
    fn_tvec_free_g <cufftDoubleComplex> ( C2 );
    fn_tvec_free_g <cufftDoubleComplex> ( C3 );

}


/**
 * \brief    CUDA kernel: Evaluate cubic polynomial and its derivatives for bulk/boundary conditions.
 *
 * This kernel computes the value or derivatives (up to third order) of a cubic polynomial with complex coefficients
 * at given node positions x, for each degree of freedom. The result is stored in the dsbnd array.
 * The computation depends on the specified derivative order (0: value, 1: first derivative, etc.).
 *
 * \param    dsbnd     Output array for polynomial or derivative values (complex, on device)
 * \param    x         Input array of node coordinates
 * \param    C3        Input array of cubic term complex coefficients
 * \param    C2        Input array of quadratic term complex coefficients
 * \param    C1        Input array of linear term complex coefficients
 * \param    C0        Input array of constant term complex coefficients
 * \param    xlen      Number of nodes
 * \param    cplxDofs  Number of complex degrees of freedom
 * \param    order     Derivative order (0: value, 1: first, 2: second, 3: third)
 */
__global__ void kernel_obt_bulk_dsbnd_LB ( cufftDoubleComplex  *dsbnd,
                                        double              *x,
                                        cufftDoubleComplex  *C3,
                                        cufftDoubleComplex  *C2, 
                                        cufftDoubleComplex  *C1, 
                                        cufftDoubleComplex  *C0, 
                                        int                 xlen,
                                        int                 cplxDofs,
                                        int                 order )
{
     int idx = threadIdx.x + blockIdx.x * blockDim.x;
     if ( idx < xlen*cplxDofs )
     {
        int i = idx / cplxDofs;
        int j = idx % cplxDofs;
        if ( order == 0 )
        {
            dsbnd[idx].x = pow(x[i],3)*C3[j].x + pow(x[i],2)*C2[j].x + x[i]*C1[j].x + C0[j].x;
            dsbnd[idx].y = pow(x[i],3)*C3[j].y + pow(x[i],2)*C2[j].y + x[i]*C1[j].y + C0[j].y;
        }
        else if ( order == 1)
        {
            dsbnd[idx].x = 3.0*pow(x[i],2)*C3[j].x + 2.0*x[i]*C2[j].x + C1[j].x;
            dsbnd[idx].y = 3.0*pow(x[i],2)*C3[j].y + 2.0*x[i]*C2[j].y + C1[j].y;
        }
        else if ( order == 2)
        {
            dsbnd[idx].x = 6.0*x[i]*C3[j].x + 2.0*C2[j].x;
            dsbnd[idx].y = 6.0*x[i]*C3[j].y + 2.0*C2[j].y;
        }
        else if ( order == 3)
        {
            dsbnd[idx].x = 6.0*C3[j].x;
            dsbnd[idx].y = 6.0*C3[j].y;
        }
        else
        {
            dsbnd[idx].x = 0.0;
            dsbnd[idx].y = 0.0;
        }
     }
}


/**
 * \brief    CUDA kernel: Evaluate a 7th-degree polynomial and its derivatives for bulk/boundary conditions.
 *
 * This kernel computes the value or derivatives (up to 7th order) of a 7th-degree polynomial with complex coefficients
 * at given node positions x, for each degree of freedom. The result is stored in the dsbnd array.
 * The computation depends on the specified derivative order (0: value, 1: first derivative, ..., 7: seventh derivative).
 *
 * \param    dsbnd     Output array for polynomial or derivative values (complex, on device)
 * \param    x         Input array of node coordinates
 * \param    C7        Input array of 7th-degree term complex coefficients
 * \param    C6        Input array of 6th-degree term complex coefficients
 * \param    C5        Input array of 5th-degree term complex coefficients
 * \param    C4        Input array of 4th-degree term complex coefficients
 * \param    C3        Input array of 3rd-degree term complex coefficients
 * \param    C2        Input array of 2nd-degree term complex coefficients
 * \param    C1        Input array of linear term complex coefficients
 * \param    C0        Input array of constant term complex coefficients
 * \param    xlen      Number of nodes
 * \param    cplxDofs  Number of complex degrees of freedom
 * \param    order     Derivative order (0: value, 1: first, ..., 7: seventh)
 */
__global__ void kernel_obt_bulk_dsbnd_LP ( cufftDoubleComplex  *dsbnd,
                                        double              *x,
                                        cufftDoubleComplex  *C7,
                                        cufftDoubleComplex  *C6, 
                                        cufftDoubleComplex  *C5, 
                                        cufftDoubleComplex  *C4, 
                                        cufftDoubleComplex  *C3,
                                        cufftDoubleComplex  *C2, 
                                        cufftDoubleComplex  *C1, 
                                        cufftDoubleComplex  *C0, 
                                        int                 xlen,
                                        int                 cplxDofs,
                                        int                 order )
{
     int idx = threadIdx.x + blockIdx.x * blockDim.x;
     if ( idx < xlen*cplxDofs )
     {
        int i = idx / cplxDofs;
        int j = idx % cplxDofs;
        if ( order == 0 )
        {
            dsbnd[idx].x =  pow(x[i],7)*C7[j].x + pow(x[i],6)*C6[j].x + pow(x[i],5)*C5[j].x + pow(x[i],4)*C4[j].x + 
                            pow(x[i],3)*C3[j].x + pow(x[i],2)*C2[j].x + x[i]*C1[j].x + C0[j].x;
            dsbnd[idx].y =  pow(x[i],7)*C7[j].y + pow(x[i],6)*C6[j].y + pow(x[i],5)*C5[j].y + pow(x[i],4)*C4[j].y +
                            pow(x[i],3)*C3[j].y + pow(x[i],2)*C2[j].y + x[i]*C1[j].y + C0[j].y;
        }
        else if ( order == 1)
        {
            dsbnd[idx].x =  7.0*pow(x[i],6)*C7[j].x + 6.0*pow(x[i],5)*C6[j].x + 5.0*pow(x[i],4)*C5[j].x +
                            4.0*pow(x[i],3)*C4[j].x + 3.0*pow(x[i],2)*C3[j].x + 2.0*x[i]*C2[j].x + C1[j].x;
            dsbnd[idx].y =  7.0*pow(x[i],6)*C7[j].y + 6.0*pow(x[i],5)*C6[j].y + 5.0*pow(x[i],4)*C5[j].y +
                            4.0*pow(x[i],3)*C4[j].y + 3.0*pow(x[i],2)*C3[j].y + 2.0*x[i]*C2[j].y + C1[j].y;
        }
        else if ( order == 2)
        {
            dsbnd[idx].x =  42.0*pow(x[i],5)*C7[j].x + 30.0*pow(x[i],4)*C6[j].x + 20.0*pow(x[i],3)*C5[j].x +
                            12.0*pow(x[i],2)*C4[j].x + 6.0*x[i]*C3[j].x + 2.0*C2[j].x;
            dsbnd[idx].y =  42.0*pow(x[i],5)*C7[j].y + 30.0*pow(x[i],4)*C6[j].y + 20.0*pow(x[i],3)*C5[j].y +
                            12.0*pow(x[i],2)*C4[j].y + 6.0*x[i]*C3[j].y + 2.0*C2[j].y;
        }
        else if ( order == 3)
        {
            dsbnd[idx].x =  210.0*pow(x[i],4)*C7[j].x + 120.0*pow(x[i],3)*C6[j].x + 60.0*pow(x[i],2)*C5[j].x +
                            24.0*x[i]*C4[j].x + 6.0*C3[j].x;
            dsbnd[idx].y = 210.0*pow(x[i],4)*C7[j].y + 120.0*pow(x[i],3)*C6[j].y + 60.0*pow(x[i],2)*C5[j].y +
                            24.0*x[i]*C4[j].y + 6.0*C3[j].y;
        }
        else if ( order == 4)
        {
            dsbnd[idx].x =  840.0*pow(x[i],3)*C7[j].x + 360.0*pow(x[i],2)*C6[j].x + 120.0*x[i]*C5[j].x + 24.0*C4[j].x;
            dsbnd[idx].y =  840.0*pow(x[i],3)*C7[j].y + 360.0*pow(x[i],2)*C6[j].y + 120.0*x[i]*C5[j].y + 24.0*C4[j].y;
        }
        else if ( order == 5)
        {
            dsbnd[idx].x =  2520.0*pow(x[i],2)*C7[j].x + 720.0*x[i]*C6[j].x + 120.0*C5[j].x;
            dsbnd[idx].y =  2520.0*pow(x[i],2)*C7[j].y + 720.0*x[i]*C6[j].y + 120.0*C5[j].y;
        }
        else if ( order == 6)
        {
            dsbnd[idx].x =  5040.0*x[i]*C7[j].x + 720.0*C6[j].x;
            dsbnd[idx].y =  5040.0*x[i]*C7[j].y + 720.0*C6[j].y;
        }
        else if ( order == 7)
        {
            dsbnd[idx].x =  5040.0*C7[j].x;
            dsbnd[idx].y =  5040.0*C7[j].y;
        }
        else
        {
            dsbnd[idx].x = 0.0;
            dsbnd[idx].y = 0.0;
        }
     }
}


/**
 * \brief    CUDA kernel: Compute linear combination of four complex vectors for boundary polynomial coefficients (LB case).
 *
 * This kernel calculates the boundary polynomial coefficients by forming a linear combination of four input complex vectors,
 * each scaled by its corresponding coefficient. The result is stored in the output array C.
 *
 * \param    C         Output array for computed complex coefficients (on device)
 * \param    f1        Input complex vector 1
 * \param    f2        Input complex vector 2
 * \param    f3        Input complex vector 3
 * \param    f4        Input complex vector 4
 * \param    cplxDofs  Number of complex degrees of freedom
 * \param    L         Domain length (not used in this kernel, but may be for interface consistency)
 * \param    f1_coeff  Scalar coefficient for f1
 * \param    f2_coeff  Scalar coefficient for f2
 * \param    f3_coeff  Scalar coefficient for f3
 * \param    f4_coeff  Scalar coefficient for f4
 */
__global__ void kernel_obt_poly_bnd_coeff_LB ( cufftDoubleComplex *C, 
                                            cufftDoubleComplex *f1,
                                            cufftDoubleComplex *f2,
                                            cufftDoubleComplex *f3,
                                            cufftDoubleComplex *f4,
                                            int                 cplxDofs,
                                            double              L,
                                            double              f1_coeff, 
                                            double              f2_coeff,
                                            double              f3_coeff,
                                            double              f4_coeff )
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if ( i < cplxDofs )
    {
        C[i].x = f1_coeff * f1[i].x + f2_coeff * f2[i].x + f3_coeff * f3[i].x + f4_coeff * f4[i].x;
        C[i].y = f1_coeff * f1[i].y + f2_coeff * f2[i].y + f3_coeff * f3[i].y + f4_coeff * f4[i].y;
    }
}


/**
 * \brief CUDA kernel: Compute linear combination of eight complex vectors for boundary polynomial coefficients (LP case).
 *
 * This kernel calculates the boundary polynomial coefficients by forming a linear combination of eight input complex vectors,
 * each scaled by its corresponding coefficient. The result is stored in the output array C.
 *
 * @param C         Output array for computed complex coefficients (on device)
 * @param f0-f7     Input complex vectors
 * @param cplxDofs  Number of complex degrees of freedom
 * @param L         Domain length (not used in this kernel, but may be for interface consistency)
 * @param f0_coeff-f7_coeff  Scalar coefficients for each input vector
 */
__global__ void kernel_obt_poly_bnd_coeff_LP ( cufftDoubleComplex *C, 
                                            cufftDoubleComplex *f0,
                                            cufftDoubleComplex *f1,
                                            cufftDoubleComplex *f2,
                                            cufftDoubleComplex *f3,
                                            cufftDoubleComplex *f4,
                                            cufftDoubleComplex *f5,
                                            cufftDoubleComplex *f6,
                                            cufftDoubleComplex *f7,
                                            int                 cplxDofs,
                                            double              L,
                                            double              f0_coeff, 
                                            double              f1_coeff,
                                            double              f2_coeff,
                                            double              f3_coeff,
                                            double              f4_coeff,
                                            double              f5_coeff,
                                            double              f6_coeff,
                                            double              f7_coeff )
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if ( i < cplxDofs )
    {
        C[i].x = f0_coeff * f0[i].x + f1_coeff * f1[i].x + f2_coeff * f2[i].x + f3_coeff * f3[i].x + 
                 f4_coeff * f4[i].x + f5_coeff * f5[i].x + f6_coeff * f6[i].x + f7_coeff * f7[i].x;
        C[i].y = f0_coeff * f0[i].y + f1_coeff * f1[i].y + f2_coeff * f2[i].y + f3_coeff * f3[i].y + 
                 f4_coeff * f4[i].y + f5_coeff * f5[i].y + f6_coeff * f6[i].y + f7_coeff * f7[i].y;
    }
}


/**
 * \brief CUDA kernel: Compute complex exponentials exp(i * k * L) for each Fourier mode.
 */
__global__ void kernel_obt_RPBkLCplx (  cufftDoubleComplex  *RPBkxCplx, 
                                        double              *projPlane,
                                        double              L,
                                        int                 cplxDofs,
                                        int                 dimPhy )
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if ( i < cplxDofs )
    {
        double tmp = projPlane[i*dimPhy + 0]*L;
        RPBkxCplx[i].x = cos( tmp );
        RPBkxCplx[i].y = sin( tmp );
    }
}

/**
 * \brief CUDA kernel: calculate iRPBk
 */
__global__ void kernel_obt_RPBkCplx ( cufftDoubleComplex *RPBkCplx, 
                                      double            *projPlane,
                                      int               cplxDofs,
                                      int               dimPhy)
{
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if ( i < cplxDofs )
    {
        RPBkCplx[i].x = 0.0;
        RPBkCplx[i].y = projPlane[i*dimPhy + 0];
    }
}



/**
 * \brief	Memory allocation for boundary;
 */
void fn_sbndv_memory_allocation	(	stu_bulk_param		*sbulkparam, 
									stu_GJP_var			*sGJPv )
{	
    sbulkparam->sbndv->nd			= sGJPv->nd;
	sbulkparam->sbndv->xlen			= sGJPv->xlen;
	sbulkparam->sbndv->cplxDofs		= sbulkparam->cplxDofs;
	sbulkparam->sbndv->polyDegree	= sGJPv->polyDegree;
	sbulkparam->sbndv->x_range		= sGJPv->x_range;

    int bndLen	= sGJPv->xlen * sbulkparam->cplxDofs;

    /* memory allocation; */
    sbulkparam->sbndv->rhoJCplx = fn_tvec_init_g <cufftDoubleComplex> ( sGJPv->nd * sbulkparam->cplxDofs );
    sbulkparam->sbndv->rhoJCplx.row = sGJPv->nd;
    sbulkparam->sbndv->rhoJCplx.col = sbulkparam->cplxDofs;
	sbulkparam->sbndv->d0bnd	= fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
    sbulkparam->sbndv->d0bnd.row = sGJPv->xlen;
    sbulkparam->sbndv->d0bnd.col = sbulkparam->cplxDofs;
	sbulkparam->sbndv->d1bnd	= fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
	sbulkparam->sbndv->d2bnd	= fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
	if ( strcmp(model_type, "LP") ==  0 )
	{
		sbulkparam->sbndv->d3bnd	= fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
		sbulkparam->sbndv->d4bnd	= fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
		sbulkparam->sbndv->d5bnd	= fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
		sbulkparam->sbndv->d6bnd	= fn_tvec_init_g <cufftDoubleComplex> ( bndLen );
	}

    checkCudaErrors( cublasCreate_v2(&sbulkparam->sbndv->cuBlasHandle) );
    checkCudaErrors( cusolverSpCreate(&sbulkparam->sbndv->cuSolverHandle) );
}


/**
 * \brief CUDA kernel: Copy a small CSR matrix into diagonal blocks of a larger CSR matrix for batched operations.
 */
__global__ void kernel_diag_CSRmat ( int* s_IA, int* s_JA, double* s_val,
                                    int* l_IA, int* l_JA, double* l_val,
                                    int row, int col, int nnz,
                                    int batchsize) 
{
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < batchsize) {
        for (int i=0; i<nnz; i++)
		{
			l_val[index * nnz + i] = s_val[i];
			l_JA[index * nnz + i]  = s_JA[i] + index * col;
		}
		for (int i=1; i<=row; i++)
		{
			l_IA[index* row + i] = s_IA[i] + index * nnz;
		}
    }
}
