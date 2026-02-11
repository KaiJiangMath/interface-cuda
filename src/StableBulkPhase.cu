/*! \file	StableBulkPhase.cu
 *
 * \brief	obtain the stable state of the bulk phase;
 *
 */

#include "Head.h"
#include "DataOperators.h"
#include "Mytimer.h"
#include "Functs.h"


/**
 * \brief	Initialization and preparation;
 *			update bulk phase to obtain the stable state;
 */
double fn_obt_stable_bulk_phase (	stu_bulk_param	*sbulkparam )
{
	printf(" <========== Fixed box, generate equilibrium state of ");
	if ( sbulkparam->sflag == 1 )
		printf("left bulk phase ==========> \n\n");
	else if ( sbulkparam->sflag == 2 )
		printf("right bulk phase ==========> \n\n");
	checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

	/* initialization and preparation; */
	fn_bulk_memory_allocation	( sbulkparam );							// memory allocation;
	fn_obt_kIndex ( sbulkparam->sfftv->indKspace, sbulkparam->NCpt ); 	// obtain Fourier k;
	fn_get_bulk_projection_plane	( sbulkparam );						// project plane; R'PBk;
	fn_get_bulk_Gsquare			( sbulkparam );							// Gsquare; |R'PBk|^2;
	fn_get_init_bulk_phase	( sbulkparam );								// obtain the initial state in Fourier space;

	/* optimize computational box; */
	int opt_iter_max = sbulkparam->opt_iter_max;
	double opt_tol	 = sbulkparam->opt_tol;
	int opt_iter = 0;
	double opt_err = 1.0;
	double hamilton, hamiltonOld;
	/* update bulk phase to obtain the stable state; */
	hamilton = fn_update_bulk_phase	( sbulkparam, opt_iter );
	hamiltonOld = hamilton;
	while ( opt_err > opt_tol && opt_iter < opt_iter_max )
	{
		fn_opt_rcpBox ( sbulkparam );								// optimize computational box;
		hamilton = fn_update_bulk_phase	( sbulkparam, opt_iter ); 	// calculate stable state;

		/* calculate error; */
		opt_err = fabs( hamilton - hamiltonOld );
		printf("\t ***** Iter %d: hamilton = % .20e\terr = % .10e.\n\n", 
				opt_iter, hamilton, opt_err);
		
		/* update energy; */
		hamiltonOld = hamilton;
		opt_iter ++ ;
	}

	/* update 'dirBox' and 'translProjBoxVec'; */
	obtDualBox(sbulkparam->rcpBox, sbulkparam->dirBox);
	fn_obt_translProjBox_vec ( sbulkparam );
	printf("rcpBox: \n");
	fn_matrix_print ( sbulkparam->rcpBox );
	printf("\n");

	char fname[FILELEN];
	if ( sbulkparam->isSave )
	{
		/* save Fourier coefficients before translation; */
		sprintf(fname, "bulk%d_rhoCplx_noTransl.dat",sbulkparam->sflag);
		fn_Ztvec_save ( sbulkparam->sfftv->rhoCplx, fname );
		sprintf(fname, "bulk%d_projPlane.dat",sbulkparam->sflag);
		fn_Dtvec_save ( sbulkparam->sfftv->projPlane, fname );
	}

	/* bulk phase add translation; */
	fn_translate_bulk_phase	( sbulkparam );

	if ( sbulkparam->isSave )
	{
		/* save Fourier coefficients after translation; */
		sprintf(fname, "bulk%d_rhoCplx_afterTransl.dat",sbulkparam->sflag);
		fn_Ztvec_save ( sbulkparam->sfftv->rhoCplx, fname );
	}

	/* save optimized reciprocal box; */
	sprintf(fname, "%s/parameter_init.dat", rsltDir);
	FILE *fp = fopen(fname, "a+");
	fprintf(fp, "\n\n");
	fprintf(fp, "bulk%d_opt_rcpBox\t\t= \n", sbulkparam->sflag);
	fn_matrix_save ( sbulkparam->rcpBox, fp);
	fclose(fp);

	/* costing time; */
	checkCudaErrors( cudaDeviceSynchronize() );
	timer.pause();
	printf("\n\t ***** time cost of the calculation of stable ");
	if ( sbulkparam->sflag == 1 )
		printf("left  bulk phase: %f seconds *****\n\n", timer.get_current_time());
	else if ( sbulkparam->sflag == 2 )
		printf("right bulk phase: %f seconds *****\n\n", timer.get_current_time());

	fn_bulk_memory_free	(sbulkparam, "stable bulk");

	return hamilton;
}



/**
 * \brief	Allocation memory for calculating stable bulk phase;
 */
void fn_bulk_memory_allocation (stu_bulk_param *sbulkparam)
{
	/* load parameters; */
	int Four_num = sbulkparam->Four_num;
	int cplxDofs = sbulkparam->cplxDofs;
	int dimPhy	 = sbulkparam->dimPhy;
	int dimCpt	 = sbulkparam->dimCpt;

	sbulkparam->sfftv->indKspace = fn_tvec_init_g<double>		( cplxDofs * dimCpt );
	sbulkparam->sfftv->indKspace.row = cplxDofs;	sbulkparam->sfftv->indKspace.col = dimCpt;
	sbulkparam->sfftv->projPlane = fn_tvec_init_g<double>		( cplxDofs * dimPhy );
	sbulkparam->sfftv->projPlane.row = cplxDofs;	sbulkparam->sfftv->projPlane.col = dimPhy;
	sbulkparam->sfftv->Gsquare   = fn_tvec_init_g<double>		( cplxDofs );

	sbulkparam->sfftv->rhoCplx   = fn_tvec_init_g<cufftDoubleComplex>	( cplxDofs );
	sbulkparam->sfftv->fftw_Ctmp = fn_tvec_init_g<cufftDoubleComplex>	( cplxDofs );
	sbulkparam->sfftv->fftw_Rtmp = fn_tvec_init_g<cufftDoubleComplex>	( cplxDofs );
	sbulkparam->sfftv->gradient  = fn_tvec_init_g<cufftDoubleComplex>	( cplxDofs );
	sbulkparam->sfftv->quadTerm  = fn_tvec_init_g<cufftDoubleComplex>	( cplxDofs );
	sbulkparam->sfftv->cubTerm   = fn_tvec_init_g<cufftDoubleComplex>	( cplxDofs );
	sbulkparam->sfftv->quarTerm  = fn_tvec_init_g<cufftDoubleComplex>	( cplxDofs );

	/* initialization; */
	fn_Ztvec_setValue (sbulkparam->sfftv->rhoCplx, 0.0, 0.0);

	/* create handles */
	checkCudaErrors( cublasCreate_v2(&sbulkparam->sfftv->cuBlasHandle) );

	/* cufftPlan;*/
	if (dimCpt == 2)
	{
		checkCudaErrors( cufftPlan2d(&sbulkparam->sfftv->cufftPlan, Four_num, Four_num, CUFFT_Z2Z) );
	}
	else if (dimCpt == 3)
	{
		checkCudaErrors( cufftPlan3d(&sbulkparam->sfftv->cufftPlan, Four_num, Four_num, Four_num, CUFFT_Z2Z) );
	}
	else if (dimCpt == 4)
	{
		/*------------------------------------------*/
    	/*  step 1: perform 2D FFT on (dim3, dim4); */
    	/*------------------------------------------*/
        int rank1 = 2;
        int n1[2] = {Four_num, Four_num}; 		// dimensions of each 2D FFT;
        
        /* input layout; */
        int inembed1[2] = {Four_num, Four_num}; // actual data dimensions;
        int istride1 = 1; 						// continuous memory access;
        int idist1 = Four_num * Four_num; 		// size of a single 2D matrix;
		int batch1 = Four_num * Four_num; 		// number of batches;

		/*-----------------------------------------*/
    	/* step 2: Perform 2D FFT on (dim1, dim2); */
		/*-----------------------------------------*/
        int rank2 = 2;
        int n2[2] = {Four_num, Four_num}; 		// new FFT dimensions;
        
        /* new memory layout parameters (note: data view has changed); */
        int inembed2[2] = {Four_num, Four_num};
        int istride2 = Four_num * Four_num; 	// key parameter: strided access;
        int idist2 = 1; 						// distance between elements in a single matrix;
		int batch2 = Four_num * Four_num; 		// new number of batches;
        
		/* create plan; */
        cufftPlanMany(&sbulkparam->sfftv->cufftPlan, rank1, n1,
                     inembed1, istride1, idist1, 		// input layout;
                     inembed1, istride1, idist1, 		// output layout (in-place computation);
                     CUFFT_Z2Z, 
                     batch1);

        cufftPlanMany(&sbulkparam->sfftv->cufftPlan2, rank2, n2,
                     inembed2, istride2, idist2,		
                     inembed2, istride2, idist2,
                     CUFFT_Z2Z,
                     batch2);
        
	}
	else
		printf("dimCpt = %d is not supported!\n", dimCpt);
}

/**
 * \brief	Get projection plane; i.e. RPBk: [cplxDofs, dimPhy];
 *			R is rotateMat;
 *			P is projMat;
 *			B is rcpBox;
 *			k is Fourier index;
 *			RPB: [dimPhy, dimCpt];		k: [cplxDofs, dimCpt];
 */
void fn_get_bulk_projection_plane	(	stu_bulk_param		*sbulkparam	)
{
	int cplxDofs = sbulkparam->cplxDofs;
	int dimPhy	 = sbulkparam->dimPhy;
	int dimCpt	 = sbulkparam->dimCpt;

	/* obtain projection wave; */
	double alpha = 1.0, beta = 0.0;
	checkCudaErrors( cublasDgemm(   sbulkparam->sfftv->cuBlasHandle, CUBLAS_OP_T, CUBLAS_OP_N, dimPhy, cplxDofs, dimCpt, 
									&alpha, sbulkparam->rotateProjBoxMat.val, dimCpt, sbulkparam->sfftv->indKspace.val, dimCpt, 
								    &beta, sbulkparam->sfftv->projPlane.val, dimPhy) );
}

/**
 * \brief	Get Gsquare; i.e. |RPBk|^2;
 *			based on 'fn_get_projection_plane';
 */
void fn_get_bulk_Gsquare			(	stu_bulk_param		*sbulkparam )
{
	int cplxDofs = sbulkparam->cplxDofs;
	int dimPhy   = sbulkparam->dimPhy;

	/* memory allocation; */
    int blockSize = 256;
    int numBlocks = (cplxDofs + blockSize - 1) / blockSize;
	kernel_get_Gsquare <<<numBlocks, blockSize>>> (  sbulkparam->sfftv->projPlane.val,
													sbulkparam->sfftv->Gsquare.val,
													cplxDofs,
													dimPhy );
}

/**
 * \brief Compute the squared norm |RPBk|^2 for each Fourier mode;
 *
 * For each index, calculates the sum of squares of the projected plane components:
 * 		Gsquare[i] = projPlane[i][0]^2 + projPlane[i][1]^2 + ... + projPlane[i][dimPhy-1]^2
 * and stores the result in the Gsquare array;
* */
__global__ void kernel_get_Gsquare ( 	double  *projPlane,
										double  *Gsquare,
										int     cplxDofs,
										int     dimPhy )
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
	if (idx < cplxDofs)
	{
		Gsquare[idx] = 0.0;
        for (int j=0; j<dimPhy; j++)
		{
			Gsquare[idx] += pow(projPlane[idx*dimPhy+j], 2);
		}
	}
}

/**
 * \brief	Get the initial state of bulk phase;
 */
void fn_get_init_bulk_phase	(	stu_bulk_param	*sbulkparam )
{
	int dimCpt   = sbulkparam->dimCpt;
	int cplxDofs = sbulkparam->cplxDofs;
	int initNum  = sbulkparam->initNum;

	int blockSize = 256;
    int numBlocks = (initNum + blockSize - 1) / blockSize;

	kernel_get_init_bulk_phase <<<numBlocks, blockSize>>> ( sbulkparam->sfftv->rhoCplx.val,
															sbulkparam->initCoeff.val,
															sbulkparam->initIndex.val,
															sbulkparam->NCpt.val,
															cplxDofs, initNum, dimCpt );
	/* mass conservation; */
	checkCudaErrors( cudaMemset(sbulkparam->sfftv->rhoCplx.val, 0, sizeof(cufftDoubleComplex)) );
}


/**
 * \brief Initialize the Fourier coefficients of the bulk phase according to the given indices and values,
 *        and handle symmetry for negative frequencies if needed.
 */
__global__ void kernel_get_init_bulk_phase  ( 	cufftDoubleComplex	*rhoCplx,
												cufftDoubleComplex	*initCoeff,
												int					*initIndex,
												int					*NCpt,
												int					cplxDofs,
												int					initNum,
												int 				dimCpt )
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < initNum)
	{
		int idx = 0;
		int kk;
		int base = 1;
        for (int j = dimCpt-1; j >= 0; j--)
        {
            kk = initIndex[i*dimCpt+j];
            if (kk < 0) kk += NCpt[j];
            idx += kk * base;
            base *= NCpt[j];
        }
		if (idx < cplxDofs)
		{
			rhoCplx[idx].x = initCoeff[i].x;
			rhoCplx[idx].y = initCoeff[i].y;
		}

		if ( initIndex[i*dimCpt+dimCpt-1] > 0 )
		{
			idx = 0;
			base = 1;
            for (int j = dimCpt-1; j >= 0; j--)
            {
                kk = -1 * initIndex[i*dimCpt+j];
                if (kk < 0) kk += NCpt[j];
                idx += kk * base;
                base *= NCpt[j];
            }
			if (idx < cplxDofs)
			{
				rhoCplx[idx].x = initCoeff[i].x;
				rhoCplx[idx].y = initCoeff[i].y;
			}
		}
	}
}


/**
 * \brief	Update bulk phase and obtain the stable bulk phase;
 */
double fn_update_bulk_phase (	stu_bulk_param		*sbulkparam,
									int				opt_iter )
{
	/* load iteration parameters; */
	double tol		= sbulkparam->tol;
	double stepSize = sbulkparam->step_size;
	int itMax		= sbulkparam->iter_max;
	int optSave		= sbulkparam->opt_save_step;
	int stepSave	= sbulkparam->save_step;
	int cplxDofs	= sbulkparam->cplxDofs;

	/* initialization; */
	int iterator = 0;
	double res = 1.0;
	double tmp, temp;
	clock_t start, finish;
	double duration, hamilton, oldHamilton, diffham;

	oldHamilton = 100.0;
	diffham		= 0.0;
	tvec<double> energy 	= fn_tvec_init_g<double> ( 3 );
	tvec<double> energy_c 	= fn_tvec_init_c<double> ( 3 );

	int blockSize = 256;
    int numBlocks = (cplxDofs + blockSize - 1) / blockSize;

	while (res > tol && iterator < itMax)
	{
		/* calculate hamilton energy; */
		fn_calc_bulk_energy ( sbulkparam, energy );
		checkCudaErrors( cudaMemcpy(energy_c.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );
		hamilton = energy_c.val[2];

		/* save data; */
		if ( iterator%sbulkparam->print_step == 0 )
		{
			printf("\nIter %d: stepSize = %.5e \t res = %.10e \t diffham = %.10e\n", 
					iterator, stepSize, res, diffham);
			printf("\t Laplace term: % .10e \t Nonlinear term: % .10e,", energy_c.val[0], energy_c.val[1]);
			printf("\t hamilton = % .10e\n", energy_c.val[2]);
		}

		diffham = hamilton - oldHamilton;
		oldHamilton = hamilton;

		kernel_update_bulk_phase <<<numBlocks, blockSize>>> (	sbulkparam->sfftv->rhoCplx.val,
																sbulkparam->sfftv->gradient.val,
																sbulkparam->sfftv->quadTerm.val,
																sbulkparam->sfftv->cubTerm.val,
																sbulkparam->sfftv->Gsquare.val,
																sbulkparam->scale_val.val,
																sbulkparam->model_xi,
																sbulkparam->model_tau,
																sbulkparam->model_gamma,
																sbulkparam->model_kappa,
																stepSize,
																cplxDofs,
																sbulkparam->scale_num );

		/* mass conservation; */
		checkCudaErrors( cudaMemset(sbulkparam->sfftv->rhoCplx.val, 0, sizeof(cufftDoubleComplex)) );
		checkCudaErrors( cudaMemset(sbulkparam->sfftv->gradient.val, 0, sizeof(cufftDoubleComplex)) );

		res = fn_Ztvec_maxAbs ( sbulkparam->sfftv->gradient );

		iterator ++;
	}

	/* output data about the stationary state; */
	fn_calc_bulk_energy ( sbulkparam, energy );
	checkCudaErrors( cudaMemcpy(energy_c.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );
	hamilton = energy_c.val[2];
	printf("\n\t ***** the bulk phase is %s\n", sbulkparam->phase);
	printf("\t ***** iterator = %d \t step size = %.3e\n", iterator, stepSize);
	printf("\t ***** res = % .10e \t diffham = % .10e\n", res, diffham);
	printf("\t ***** Laplace term: % .15e,\t Nonlinear term: % .15e\n", 
			energy_c.val[0], energy_c.val[1]);
	printf("\t ***** hamilton = % .20e\n\n", energy_c.val[2]);

	fn_tvec_free_c<double> ( energy_c );
	fn_tvec_free_g<double> ( energy );

	return hamilton;
}


/**
 * \brief Update Fourier coefficients of the bulk phase using a semi-implicit scheme;
 */
__global__ void kernel_update_bulk_phase	 (	cufftDoubleComplex 	*rhoCplx,
												cufftDoubleComplex 	*gradient,
												cufftDoubleComplex 	*quadTerm,
												cufftDoubleComplex 	*cubTerm,
												double				*Gsquare,
												double				*scale_val,
												double 				model_xi,
												double				model_tau,
												double				model_gamma,
												double				model_kappa,
												double 				stepSize,
												int					cplxDofs,
												int				 	scale_num )
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < cplxDofs)
	{
		/* [(q0^2-|G|^2)*(q1^2-|G|^2)*...]^2; */
		double tmp;
		double temp = 1.0;
		for (int j = 0; j < scale_num; j++)
		{
			tmp = pow(scale_val[j], 2) - Gsquare[i];
			temp *= pow(tmp, 2);
		}

		/* calculate gradient part; */
		gradient[i].x = -model_tau*rhoCplx[i].x - model_gamma*quadTerm[i].x + model_kappa*cubTerm[i].x;
		gradient[i].y = -model_tau*rhoCplx[i].y - model_gamma*quadTerm[i].y + model_kappa*cubTerm[i].y;

		/* semi-implicit scheme to update rhoCplx; */
		rhoCplx[i].x -= stepSize * gradient[i].x;
		rhoCplx[i].y -= stepSize * gradient[i].y;
		rhoCplx[i].x /= (1.0 + stepSize * temp *model_xi);
		rhoCplx[i].y /= (1.0 + stepSize * temp * model_xi);

		/* update gradient error; */
		gradient[i].x += model_xi * temp * rhoCplx[i].x;
		gradient[i].y += model_xi * temp * rhoCplx[i].y;
	}
}




/**
 * \brief	Optimize the computational box;
 */
void fn_opt_rcpBox		( stu_bulk_param		*sbulkparam )
{
	int bbType	 = sbulkparam->box_bbType;
	int	iter_max = sbulkparam->box_iter_max;
	double step0 = sbulkparam->box_step_size;
	double  tol	 = sbulkparam->box_tol;

	/* memory allocation; */
	int row = sbulkparam->rcpBox.row;
	int col = sbulkparam->rcpBox.col;
	int ele = row * col;
	
	tvec<double> box0		= fn_tvec_init_g<double> ( ele );
	tvec<double> box1		= fn_tvec_init_g<double> ( ele );
	tvec<double> box		= fn_tvec_init_g<double> ( ele );
	tvec<double> boxDiff	= fn_tvec_init_g<double> ( ele );
	tvec<double> gradBOld	= fn_tvec_init_g<double> ( ele );
	tvec<double> gradB		= fn_tvec_init_g<double> ( ele );
	gradB.row = row;	gradB.col = col; 
	tvec<double> gradBDiff	= fn_tvec_init_g<double> ( ele );

	checkCudaErrors( cudaMemcpy( box0.val, sbulkparam->rcpBox.val, sizeof(double)*ele, cudaMemcpyDeviceToDevice) );
	checkCudaErrors( cudaMemcpy( box.val,  sbulkparam->rcpBox.val, sizeof(double)*ele, cudaMemcpyDeviceToDevice) );

	/* the step length for computing difference quotient; */
	double dh = 1.0e-4;

	/* initialization; */
	int		iter = 0;
	double  err	 = 1.0;
	double	step_size = step0;
	double lham, rham;
	tvec<double> energy   = fn_tvec_init_g<double> ( 3 );
	tvec<double> energy_c = fn_tvec_init_c<double> ( 3 );

	double alpha;
	
	/* recurrence for updating the computational box; */
	while ( err > tol && iter < iter_max )
	{
		/* compute the gradient box; */
		fn_Dtvec_setValue (gradB, 0.0);
		if ( strcmp ( sbulkparam->boxType, "cube" ) == 0 )
		{
			/* calculate the energy of boxOld + dh; */
			checkCudaErrors( cudaMemcpy( sbulkparam->rcpBox.val, box.val, sizeof(double)*ele, cudaMemcpyDeviceToDevice) );
			fn_Dtvec_addDiagValue 			(sbulkparam->rcpBox, dh);
			fn_obt_rotateProjBox_matrix 	( sbulkparam );
			fn_get_bulk_projection_plane	( sbulkparam );	// project plane; R'PBk;
			fn_get_bulk_Gsquare				( sbulkparam );	// Gsquare; |R'PBk|^2;
			fn_calc_bulk_energy 			( sbulkparam, energy );
			checkCudaErrors( cudaMemcpy(energy_c.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );
			rham = energy_c.val[2];
		
			/* calculate the energy of boxOld - dh; */
			fn_Dtvec_addDiagValue (sbulkparam->rcpBox, -2.0*dh);
			fn_obt_rotateProjBox_matrix 	( sbulkparam );
			fn_get_bulk_projection_plane	( sbulkparam );	// project plane; RPBk;
			fn_get_bulk_Gsquare				( sbulkparam );	// Gsquare; |RPBk|^2;
			fn_calc_bulk_energy 			( sbulkparam, energy );
			checkCudaErrors( cudaMemcpy(energy_c.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );
			lham = energy_c.val[2];

			/* gradient box; */
			fn_Dtvec_setDiagValue (gradB, (rham-lham)/(2.0*dh));
		}
		else if ( strcmp ( sbulkparam->boxType, "cuboid" ) == 0 )
		{
			/* calculate the energy of boxOld + dh; */
			checkCudaErrors( cudaMemcpy( sbulkparam->rcpBox.val, box.val, sizeof(double)*ele, cudaMemcpyDeviceToDevice) );
			fn_cuboidBox_add ( sbulkparam->rcpBox, dh );
			fn_obt_rotateProjBox_matrix 	( sbulkparam );
			fn_get_bulk_projection_plane	( sbulkparam );	// project plane; R'PBk;
			fn_get_bulk_Gsquare				( sbulkparam );	// Gsquare; |R'PBk|^2;
			fn_calc_bulk_energy 			( sbulkparam, energy );
			checkCudaErrors( cudaMemcpy(energy_c.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );
			rham = energy_c.val[2];
		
			/* calculate the energy of boxOld - dh; */
			fn_cuboidBox_add ( sbulkparam->rcpBox, -2.0*dh );
			fn_obt_rotateProjBox_matrix 	( sbulkparam );
			fn_get_bulk_projection_plane	( sbulkparam );	// project plane; RPBk;
			fn_get_bulk_Gsquare				( sbulkparam );	// Gsquare; |RPBk|^2;
			fn_calc_bulk_energy 			( sbulkparam, energy );
			checkCudaErrors( cudaMemcpy(energy_c.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );
			lham = energy_c.val[2];

			/* gradient box; */
			checkCudaErrors( cudaMemset(gradB.val, 0, sizeof(double)*gradB.len) );
			fn_cuboidBox_add ( gradB, (rham-lham)/(2.0*dh) );	
		}
		else if ( strcmp ( sbulkparam->boxType, "hex" ) == 0 )
		{
			/* calculate the energy of boxOld + dh; */
			checkCudaErrors( cudaMemcpy( sbulkparam->rcpBox.val, box.val, sizeof(double)*ele, cudaMemcpyDeviceToDevice) );
			fn_hexBox_add ( sbulkparam->rcpBox, dh );
			fn_obt_rotateProjBox_matrix 	( sbulkparam );
			fn_get_bulk_projection_plane	( sbulkparam );	// project plane; R'PBk;
			fn_get_bulk_Gsquare				( sbulkparam );	// Gsquare; |R'PBk|^2;
			fn_calc_bulk_energy 			( sbulkparam, energy );
			checkCudaErrors( cudaMemcpy(energy_c.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );
			rham = energy_c.val[2];
		
			/* calculate the energy of boxOld - dh; */
			fn_hexBox_add (sbulkparam->rcpBox, -2.0*dh);
			fn_obt_rotateProjBox_matrix 	( sbulkparam );
			fn_get_bulk_projection_plane	( sbulkparam );	// project plane; R'PBk;
			fn_get_bulk_Gsquare				( sbulkparam );	// Gsquare; |R'PBk|^2;
			fn_calc_bulk_energy 			( sbulkparam, energy );
			checkCudaErrors( cudaMemcpy(energy_c.val, energy.val, sizeof(double)*3, cudaMemcpyDeviceToHost) );
			lham = energy_c.val[2];

			/* gradient box; */
			checkCudaErrors( cudaMemset(gradB.val, 0, sizeof(double)*gradB.len) );
			fn_hexBox_add ( gradB, (rham-lham)/(2.0*dh) );
		}
		else
		{
			printf("Error setting 'boxType' in optimization of rcpBox .\n");
		}
		
		/* stepping size; */
		if ( iter == 0 )
		{
			step_size = step0;	// the initial stepping size;
		}
		else
		{
			/* boxDiff = 'box' - 'boxOld' = 'box1' - 'box0' ; */
			alpha = -1.0;
			checkCudaErrors( cudaMemcpy( boxDiff.val, box1.val, sizeof(double)*ele, cudaMemcpyDeviceToDevice) );
			checkCudaErrors( cublasDaxpy( sbulkparam->cuBlasHandle, ele, &alpha, box0.val, 1, boxDiff.val, 1) );

			/* gradBDiff = 'gradB' - 'gradBOld'; */
			checkCudaErrors( cudaMemcpy( gradBDiff.val, gradB.val, sizeof(double)*ele, cudaMemcpyDeviceToDevice) );
			checkCudaErrors( cublasDaxpy( sbulkparam->cuBlasHandle, ele, &alpha, gradBOld.val, 1, gradBDiff.val, 1) );

			/* BB stepping size; */
			double bbTmp0, bbTmp1, bbStep;
			if ( bbType == 1 )
			{
				/* BB stepping size (type 1); */
				checkCudaErrors( cublasDdot( sbulkparam->cuBlasHandle, ele, boxDiff.val, 1, boxDiff.val, 1, &bbTmp0 ) );
				checkCudaErrors( cublasDdot( sbulkparam->cuBlasHandle, ele, boxDiff.val, 1, gradBDiff.val, 1, &bbTmp1 ) );
			}
			else
			{
				/* BB stepping size (type 2); */
				checkCudaErrors( cublasDdot( sbulkparam->cuBlasHandle, ele, boxDiff.val, 1, gradBDiff.val, 1, &bbTmp0 ) );
				checkCudaErrors( cublasDdot( sbulkparam->cuBlasHandle, ele, gradBDiff.val, 1, gradBDiff.val, 1, &bbTmp1 ) );
			}
			step_size  = bbTmp0 / bbTmp1;
		}

		/* update computational box; */
		alpha = -step_size;
		checkCudaErrors( cublasDaxpy( sbulkparam->cuBlasHandle, ele, &alpha, gradB.val, 1, box.val, 1) );

		/* update; */
		if ( iter > 0 )
			checkCudaErrors( cudaMemcpy( box0.val, box1.val, sizeof(double)*ele, cudaMemcpyDeviceToDevice) );
		checkCudaErrors( cudaMemcpy( box1.val, box.val, sizeof(double)*ele, cudaMemcpyDeviceToDevice) );
		checkCudaErrors( cudaMemcpy( gradBOld.val, gradB.val, sizeof(double)*ele, cudaMemcpyDeviceToDevice) );

		/* calculate gradient error; */
		err = fn_Dtvec_max ( gradB );
		printf("\t\t === > iter %d: step_size = %.5e \t res = % .15e\n", iter, step_size, err );
		iter ++ ;
	}

	/* update the optimized result; */
	checkCudaErrors( cudaMemcpy( sbulkparam->rcpBox.val, box.val, sizeof(double)*ele, cudaMemcpyDeviceToDevice) );
	printf("rcpBox: \n");
	fn_matrix_print ( sbulkparam->rcpBox );
	printf("\n");
	fn_obt_rotateProjBox_matrix 	( sbulkparam );
	fn_get_bulk_projection_plane	( sbulkparam );	// project plane; RPBk;
	fn_get_bulk_Gsquare				( sbulkparam );	// Gsquare; |RPBk|^2;

	/* release memory; */
	fn_tvec_free_g<double> ( box0 );
	fn_tvec_free_g<double> ( box1 );
	fn_tvec_free_g<double> ( box );
	fn_tvec_free_g<double> ( boxDiff );
	fn_tvec_free_g<double> ( gradBOld );
	fn_tvec_free_g<double> ( gradB );
	fn_tvec_free_g<double> ( gradBDiff );
	fn_tvec_free_g<double> ( energy );
	fn_tvec_free_c<double> ( energy_c );
}


/**
 * \brief	Calculate the free energy of bulk phase;
 */
void fn_calc_bulk_energy (	stu_bulk_param		*sbulkparam, 
							tvec<double>		energy )
{
	int cplxDofs = sbulkparam->cplxDofs;
	tvec<cufftDoubleComplex> DiffTerm		= fn_tvec_init_g<cufftDoubleComplex> ( cplxDofs );
	tvec<cufftDoubleComplex> DiffTermTmp	= fn_tvec_init_g<cufftDoubleComplex> ( cplxDofs );

	/* DiffTermTmp = (q0^2-|G|^2) * (q1^2-|G|^2) * ... * rhoCplx; */
	int blockSize = 256;
    int numBlocks = (cplxDofs + blockSize - 1) / blockSize;
	kernel_get_DiffTerm <<<numBlocks, blockSize>>> ( 	DiffTermTmp.val,
														sbulkparam->sfftv->rhoCplx.val,
														sbulkparam->sfftv->Gsquare.val,
														sbulkparam->scale_val.val,
														sbulkparam->scale_num,
														cplxDofs );

	/* convolution calculation; */
	fn_convolution(	DiffTermTmp, DiffTerm, sbulkparam->sfftv, 2); 	// [(nabla^2+q0^2)*(nabla^2+q1^2)*...*rho]^2;
	fn_convolution(	sbulkparam->sfftv->rhoCplx, sbulkparam->sfftv->quadTerm, 
					sbulkparam->sfftv, 2);				 			// rho^2;
	fn_convolution(	sbulkparam->sfftv->rhoCplx, sbulkparam->sfftv->cubTerm, 
					sbulkparam->sfftv, 3); 							// rho^3;
	fn_convolution(	sbulkparam->sfftv->rhoCplx, sbulkparam->sfftv->quarTerm, 
					sbulkparam->sfftv, 4); 							// rho^4;

	kernel_calc_bulk_energy <<<1,1>>> (	energy.val,
										DiffTerm.val, 
										sbulkparam->sfftv->quadTerm.val, 
										sbulkparam->sfftv->cubTerm.val,
										sbulkparam->sfftv->quarTerm.val,
										sbulkparam->model_xi,
										sbulkparam->model_tau,
										sbulkparam->model_gamma,
										sbulkparam->model_kappa );

	fn_tvec_free_g<cufftDoubleComplex> ( DiffTerm );
	fn_tvec_free_g<cufftDoubleComplex> ( DiffTermTmp );
}


/**
 * \brief	Kernel function to calculate the DiffTermTmp;
 *			DiffTermTmp = (q0^2-|G|^2) * (q1^2-|G|^2) * ... * rhoCplx;
 *
 */
__global__ void kernel_get_DiffTerm (	cufftDoubleComplex	*DiffTermTmp,
										cufftDoubleComplex	*rhoCplx,
										double				*Gsquare,
										double 				*scale_val,
										int 				scale_num,
										int					cplxDofs )
{
	int i = threadIdx.x + blockIdx.x * blockDim.x;
	if (i < cplxDofs)
	{
		double Difftmp = 1.0;
		for (int j=0; j < scale_num; j++)
		{
			Difftmp *= pow(scale_val[j], 2) - Gsquare[i];
		}
		DiffTermTmp[i].x = Difftmp*rhoCplx[i].x;
		DiffTermTmp[i].y = Difftmp*rhoCplx[i].y;
	}
}


/**
 * \brief	Kernel function to calculate the bulk energy;
 *
 */
__global__ void kernel_calc_bulk_energy (	double 				*energy,
											cufftDoubleComplex 	*DiffTerm, 
											cufftDoubleComplex 	*quadTerm, 
											cufftDoubleComplex 	*cubTerm,
											cufftDoubleComplex 	*quarTerm,
											double				model_xi,
											double				model_tau,
											double				model_gamma,
											double				model_kappa )
{
	/* interaction energy; operator part; */
	energy[0] = DiffTerm[0].x * model_xi/2.0;
	/* entropy energy; nonlinear part; */
	energy[1] = -quadTerm[0].x	* model_tau/2.0 - cubTerm[0].x * model_gamma/3.0 + quarTerm[0].x * model_kappa/4.0; 
	/* hamilton energy; */
	energy[2] = energy[0] + energy[1];
}
					

/**
 * \brief	Take translation in the bulk phase;
 */
void fn_translate_bulk_phase	(	stu_bulk_param		*sbulkparam )
{
	/* parameters; */
	int dimCpt	 = sbulkparam->dimCpt;
	int cplxDofs = sbulkparam->cplxDofs;
	double alpha = 1.0;
	double beta  = 0.0;
	tvec<double> translVal = fn_tvec_init_g <double> (cplxDofs);
	checkCudaErrors( cublasDgemm(	sbulkparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, 1, cplxDofs, dimCpt, 
									&alpha, sbulkparam->translProjBoxVec.val, 1, sbulkparam->sfftv->indKspace.val, dimCpt, &beta, translVal.val, 1) );
	int blockSize = 256;
    int numBlocks = (cplxDofs + blockSize - 1) / blockSize;
	kernel_obt_translate_bulk <<<numBlocks, blockSize>>> ( sbulkparam->sfftv->rhoCplx.val, translVal.val, cplxDofs );

	fn_tvec_free_g <double> ( translVal );
}

/**
 * \brief	Kernel function for translation in the bulk phase;
 * \param	rhoCplx		: Fourier coefficients, \hat{\phi}(k);
 * \param	translVal	: translation, PBk*t;
 * \param	cplxDofs	: The number of k;
 */
__global__ void kernel_obt_translate_bulk ( cufftDoubleComplex 	*rhoCplx,
											double		 		*translVal,
											int					cplxDofs )
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if ( idx < cplxDofs )
	{
		double tmpReal;
		double tmpCplx;
		tmpReal = rhoCplx[idx].x;
		tmpCplx = rhoCplx[idx].y;
		rhoCplx[idx].x = tmpReal*cos(translVal[idx]) - tmpCplx*sin(translVal[idx]);
		rhoCplx[idx].y = tmpReal*sin(translVal[idx]) + tmpCplx*cos(translVal[idx]);
	}

}

/**
 * \brief	Add a small value to hex box;
 *
 */
void fn_hexBox_add (tvec<double> rcpBox, double dh)
{
    kernel_hexBox_add <<<1, 1>>> (rcpBox.val, dh);
}

/**
 * \brief Kernel function to add a small value to the hexagonal rcpbox;
 * 
 */
__global__ void kernel_hexBox_add (double *rcpBox, double dh)
{
	int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index == 0)
	{
		rcpBox[0] += dh;
		rcpBox[1] += 0.5*dh;
		rcpBox[3] += sqrt(3.0)/2.0*dh;
	}
}


/**
 * \brief	Add a small value to cuboid rcpbox;
 * 
 */
void fn_cuboidBox_add (tvec<double> rcpBox, double dh)
{
    kernel_cuboidBox_add <<<1, 1>>> (rcpBox.val, dh);
}

/**
 * \brief Kernel function to add a small value to the cuboid rcpbox;
 *
 */
__global__ void kernel_cuboidBox_add (double *rcpBox, double dh)
{
	int index = threadIdx.x + blockIdx.x * blockDim.x;
	double ba = rcpBox[4]/rcpBox[0];
	double ca = rcpBox[8]/rcpBox[0];
    if (index == 0)
	{
		rcpBox[0] += dh;
		rcpBox[4] += ba*dh;
		rcpBox[8] += ca*dh;
	}
}

