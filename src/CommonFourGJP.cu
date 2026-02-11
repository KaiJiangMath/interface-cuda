/*! \file	CommonFourGJP.cu
 *
 * \brief	Transform rhoJCplx (in the space of Fourier and GJPs) to 
 *			the common space (Fourier and GJPs);
 */

#include "Data.h"
#include "DataOperators.h"
#include "Head.h"
#include "Mytimer.h"
#include "Functs.h"



/**
 * \brief	Initialization and preparation;
 *			Transform rhoJCplx of the two bulk phases in a common space;	
 *
 * \param	sbulkparam:		the structure body for bulk phases;
 * \param	ssysparam:		the structure body for the interface system;
 *
 */
void fn_common_Fourier_GJP (    stu_bulk_param		*sbulkparam1,
								stu_bulk_param		*sbulkparam2,
								stu_system_param	*ssysparam )
{
	printf(" <========== Transform to the common space ==========> \n\n");
	checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

	/* obtain the projection plane about the common 'rotateProjBoxMat'; */
	fn_get_system_projection_plane ( ssysparam );

    /**
	 * re-represent by the common 'rotateProjBoxMat';
	 *	including 'rhoJCplx', 'd0bnd', ...;
	 */
	fn_total_re_represent_common ( sbulkparam1, ssysparam);
	fn_total_re_represent_common ( sbulkparam2, ssysparam);
    
	/* release memory about 'sbndv'; */
	fn_bnd_memory_free ( sbulkparam1->sbndv, "total" );
	fn_bnd_memory_free ( sbulkparam2->sbndv, "total" );

	checkCudaErrors( cudaDeviceSynchronize() );
	timer.pause();
	printf("\n\t ***** time cost of transformation to the common space: ");
	printf("%f seconds *****\n\n", timer.get_current_time());
}



/**
 * \brief	summarization of 'fn_re_represent_common';
 */
void fn_total_re_represent_common ( stu_bulk_param		    *sbulkparam,
								   	stu_system_param		*ssysparam )
{
	/* memory allocation; */
	fn_common_memory_alloc (	sbulkparam->sbndv, sbulkparam->srebndv, 
								ssysparam->cplxReDofs, "total");

	/* re-represent 'rhoJCplx' by the common 'rotateProjBoxMat'; */
	fn_re_represent_common (    sbulkparam, ssysparam, sbulkparam->sbndv->rhoJCplx, 
								sbulkparam->srebndv->rhoJCplx,
								"rhoReJCplx");

	fn_re_represent_common (    sbulkparam, ssysparam, sbulkparam->sbndv->d0bnd, 
                                sbulkparam->srebndv->d0bnd, 
								"d0rebnd");

	fn_re_represent_common (    sbulkparam, ssysparam, sbulkparam->sbndv->d1bnd, 
                                sbulkparam->srebndv->d1bnd, 
								"d1rebnd");

	fn_re_represent_common (    sbulkparam, ssysparam, sbulkparam->sbndv->d2bnd, 
                                sbulkparam->srebndv->d2bnd, 
								"d2rebnd");
								
    if ( strcmp(model_type, "LP") == 0 )
    {
        fn_re_represent_common (sbulkparam, ssysparam, sbulkparam->sbndv->d3bnd, 
                                sbulkparam->srebndv->d3bnd, "d3rebnd");
        fn_re_represent_common (sbulkparam, ssysparam, sbulkparam->sbndv->d4bnd, 
                                sbulkparam->srebndv->d4bnd, "d4rebnd");
        fn_re_represent_common (sbulkparam, ssysparam, sbulkparam->sbndv->d5bnd, 
                                sbulkparam->srebndv->d5bnd, "d5rebnd");
        fn_re_represent_common (sbulkparam, ssysparam, sbulkparam->sbndv->d6bnd, 
                                sbulkparam->srebndv->d6bnd, "d6rebnd");
    }

	/* save */
    if ( sbulkparam->isSave)
	{
		char saveStr[FILELEN];
		sprintf(saveStr, "bulk%d_rhoReJCplx.dat",sbulkparam->sflag);
		fn_Ztvec_save ( sbulkparam->srebndv->rhoJCplx, saveStr );
		sprintf(saveStr, "bulk%d_d0rebnd.dat",sbulkparam->sflag);
		fn_Ztvec_save ( sbulkparam->srebndv->d0bnd, saveStr );
		/* system density */
		fn_disp_bulk_common_density ( sbulkparam, ssysparam );
	}

}


/**
 * \brief	Re-represent 'rhoJCplx' in the common 'rotateProjBoxMat';
 *			Re-represent 'd0bnd', ... in the common 'rotateProjBoxMat';
 *
 * \param	sbulkparam:		provide projection plane about bulk phases;
 * \param	ssysparam:		provide projection plane about the interface system;
 * \param	origBulk:		the original bulk phase (projected in the system);
 * \param	reComBulk:		the bulk phase transformed by the common 'rotateProjBoxMat';
 * \param	saveStr:		a string for saving data;
 *
 * \note!	The essential spectra are consistent;
 */
void fn_re_represent_common	(	stu_bulk_param				*sbulkparam,
                                stu_system_param			*ssysparam,
                                tvec<cufftDoubleComplex>	origBulk,
                                tvec<cufftDoubleComplex>	reComBulk,
                                const char					*saveStr )
{
	/* load parameters; */
	double tol 	   = 1e-10;
	int nd		   = sbulkparam->sbndv->nd; 
	int xlen	   = sbulkparam->sbndv->xlen;
	int cplxDofs   = sbulkparam->sbndv->cplxDofs; // the number of spectra in bulk phase;
	int dimPhy     = sbulkparam->dimPhy;
	int dimRePhy   = ssysparam->dimRePhy;
	int dimReCpt   = ssysparam->dimReCpt;
	int cplxReDofs = ssysparam->cplxReDofs;		 // the number of spectra for re-representation;

	/* considering two cases: 'rhoJCplx'; 'd0bnd',...; */
	int nj;
	if ( strcmp(saveStr, "rhoReJCplx") == 0 ) nj = nd;
	else nj = xlen;

	/* initialization of results; */
    fn_Ztvec_setValue ( reComBulk, 0.0, 0.0 );

	/* re-representation of 'rhoJCplx'; */
	int blockSize = 256;
    int numBlocks = (cplxReDofs + blockSize - 1) / blockSize;
	kernel_re_represent_common <<<numBlocks, blockSize>>>(	origBulk.val, 
                                                            reComBulk.val,
                                                            sbulkparam->sfftv->projPlane.val,
                                                            ssysparam->sfftv->projPlane.val,
                                                            cplxDofs,
                                                            cplxReDofs,
                                                            dimPhy,
                                                            dimRePhy,
                                                            nj,
                                                            tol );
}


/**
 * \brief CUDA kernel: Transform bulk phase data to the common projection plane by matching Fourier modes within a given tolerance.
 */
__global__ void kernel_re_represent_common (    cufftDoubleComplex	*origBulk,
												cufftDoubleComplex	*reComBulk,
												double				*bulk_projPlane,
												double				*sys_projPlane,
												int					cplxDofs,
												int					cplxReDofs,
												int					dimPhy,
												int					dimRePhy,
												int					nj,
												double 				tol )
{
	int sys_index = blockIdx.x * blockDim.x + threadIdx.x;
	if (sys_index < cplxReDofs)
	{
		int ind0, ind1;
		double res, tmp0, tmp1;
		for (int bulk_index = 0; bulk_index < cplxDofs; bulk_index ++)
		{
			res = 0.0;
			for (int j = 0; j < dimRePhy; j++)
			{
				tmp0 = bulk_projPlane[bulk_index*dimPhy + j+1];
				tmp1 = sys_projPlane[sys_index*dimRePhy + j];
				res += pow(tmp0-tmp1, 2);
			}
			res = sqrt(res);
			if ( res < tol )
			{
				for ( int j1 = 0; j1 < nj; j1++ )	// same spectra;
				{
					ind0 = j1 * cplxDofs + bulk_index;
					ind1 = j1 * cplxReDofs + sys_index;
					reComBulk[ind1].x += origBulk[ind0].x;
					reComBulk[ind1].y += origBulk[ind0].y;
				}
			}
		}
	}
}




/**
 * \brief	memory allocation;
 *
 * \param	sbndv:		provide parameters;
 * \param	sobjbndv:	the objective structure body;
 * \param	cplxReDofs:	a parameter provided by 'ssysparam';
 */
void fn_common_memory_alloc (   stu_bnd_var		*sbndv,
							 	stu_bnd_var	    *sobjbndv,
								int				cplxReDofs,
								const char		*memType)
{
	sobjbndv->polyDegree = sbndv->polyDegree;
	sobjbndv->nd		 = sbndv->nd;
	sobjbndv->xlen		 = sbndv->xlen;
	sobjbndv->cplxDofs	 = cplxReDofs;
	sobjbndv->x_range	 = sbndv->x_range;

	int rhoLen = sobjbndv->nd   * sobjbndv->cplxDofs;
	sobjbndv->rhoJCplx	= fn_tvec_init_g<cufftDoubleComplex> ( rhoLen );
    sobjbndv->rhoJCplx.row = sobjbndv->nd;  sobjbndv->rhoJCplx.col = sobjbndv->cplxDofs;

	int bndLen = sobjbndv->xlen * sobjbndv->cplxDofs;
	sobjbndv->d0bnd		= fn_tvec_init_g<cufftDoubleComplex> (bndLen);
    sobjbndv->d0bnd.row = sobjbndv->xlen;  sobjbndv->d0bnd.col = sobjbndv->cplxDofs;
	sobjbndv->d2bnd		= fn_tvec_init_g<cufftDoubleComplex> (bndLen);

	if ( strcmp(model_type, "LP") == 0 )
	{
		sobjbndv->d4bnd		= fn_tvec_init_g<cufftDoubleComplex> (bndLen);
		sobjbndv->d6bnd		= fn_tvec_init_g<cufftDoubleComplex> (bndLen);
	}

	if ( strcmp(memType, "total") == 0 )
	{
		sobjbndv->d1bnd		= fn_tvec_init_g<cufftDoubleComplex> (bndLen);
		if ( strcmp(model_type, "LP") == 0 )
		{
			sobjbndv->d3bnd	= fn_tvec_init_g<cufftDoubleComplex> (bndLen);
			sobjbndv->d5bnd	= fn_tvec_init_g<cufftDoubleComplex> (bndLen);
		}
	}

	checkCudaErrors( cublasCreate_v2(   &sobjbndv->cuBlasHandle) );
    checkCudaErrors( cusolverSpCreate(  &sobjbndv->cuSolverHandle) );
}


/**
 * \brief	Get projection plane in the interface system; i.e. R'PBk;
 *			R is rotateMat;
 *			P is projMat;
 *			B is rcpBox;
 *			k is Fourier index;
 *			R'PB: [dimRePhy, dimReCpt];		k: [dimReCpt, 1];
 */
void fn_get_system_projection_plane ( stu_system_param	*ssysparam )
{
	/* parameters; */
	int dimRePhy	  = ssysparam->dimRePhy;
	int dimReCpt	  = ssysparam->dimReCpt;
	int Four_num	  = ssysparam->Four_num;
	int cplxReDofs    = pow(Four_num, dimReCpt);
	ssysparam->cplxReDofs = cplxReDofs;
	/* memory allocation; */
	ssysparam->NCpt = fn_tvec_init_g<int> (dimReCpt);
    fn_Itvec_setValue ( ssysparam->NCpt, Four_num );

    checkCudaErrors( cublasCreate_v2(&ssysparam->sfftv->cuBlasHandle));

	ssysparam->sfftv->indKspace = fn_tvec_init_g<double> (cplxReDofs*dimReCpt);
	ssysparam->sfftv->projPlane = fn_tvec_init_g<double> (cplxReDofs*dimRePhy);
	ssysparam->sfftv->indKspace.row = cplxReDofs;	ssysparam->sfftv->indKspace.col = dimReCpt;
	ssysparam->sfftv->projPlane.row = cplxReDofs;	ssysparam->sfftv->projPlane.col = dimRePhy;
	
	fn_obt_kIndex ( ssysparam->sfftv->indKspace, ssysparam->NCpt );

	/* obtain projection wave; */
	double alpha = 1.0, beta = 0.0;
	checkCudaErrors( cublasDgemm(   ssysparam->sfftv->cuBlasHandle, CUBLAS_OP_T, CUBLAS_OP_N, dimRePhy, cplxReDofs, dimReCpt,
							&alpha, ssysparam->rotateProjBoxMat.val, dimReCpt, ssysparam->sfftv->indKspace.val, dimReCpt, 
							&beta,  ssysparam->sfftv->projPlane.val, dimRePhy) );
}
