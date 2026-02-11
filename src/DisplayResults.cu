/*! \file	DisplayResults.cu
 *
 * \brief	
 */

#include "Data.h"
#include "Head.h"
#include "DataOperators.h"
#include "Mytimer.h"
#include "Functs.h"




/**
 * 
 * 
 * 
 */
// void fn_disp_bulk_unit_cell_density (stu_bulk_param		*sbulkparam, 
// 									stu_system_param	*ssysparam)
// {
// }


void fn_disp_bulk_xUniform_density (stu_bulk_param		*sbulkparam, 
								    stu_system_param	*ssysparam)
{
    /* parameters; */
	int		nd		= sbulkparam->sbndv->nd;
	int		xlen	= sbulkparam->sbndv->xlen;
	int    cplxDofs = sbulkparam->sbndv->cplxDofs;
    int     dimPhy  = sbulkparam->dimPhy;
    double 	x_start = -1.0*ssysparam->x_range;
	double 	y_start = ssysparam->y_start;
	double 	z_start = ssysparam->z_start;
    double	x_range = 2.0*ssysparam->x_range + 2.0*ssysparam->x_range/(xlen-1);
	double	y_range = ssysparam->y_range;
	double	z_range = ssysparam->z_range;
	int		y_num	= ssysparam->y_num;
	int		z_num	= ssysparam->z_num;

    checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

    tvec<double> x = fn_tvec_init_g <double> ( xlen );
    int blockSize = 256;
    int numBlocks = (xlen + blockSize - 1) / blockSize;
    kernel_uniform_dispersion <<<numBlocks, blockSize>>> (x.val, x_start, x_range, xlen);
    fn_Dtvec_save ( x, "x_uniform.dat" );

    if (dimPhy == 2)
    {
        /* GPU memory */
        tvec<double> y = fn_tvec_init_g <double> ( y_num );
        tvec<double> density     = fn_tvec_init_g <double> (xlen*y_num);
        density.row = xlen; density.col = y_num;
        
        /* obtain uniform dispersion of y- and z- diretion */
        numBlocks = (y_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (y.val, y_start, y_range, y_num);
                                        
        numBlocks = (xlen*y_num + blockSize - 1) / blockSize;
        kernel_disp_bulk_xLG_dendity <<<numBlocks, blockSize>>> ( density.val, 
                                                                sbulkparam->sfftv->rhoCplx.val, 
                                                                sbulkparam->sfftv->projPlane.val,
                                                                x.val,
                                                                y.val,
                                                                xlen, y_num, cplxDofs, dimPhy );
        char saveStr[FILELEN];
        sprintf(saveStr, "bulk%d_xUniform_density.dat", sbulkparam->sflag);
        fn_Dtvec_save ( density, saveStr );

        /* free */
        fn_tvec_free_g <double> ( y );
        fn_tvec_free_g <double> ( density );
    }
    else if (dimPhy == 3)
    {
        /* GPU memory */
        tvec<double> y = fn_tvec_init_g <double> ( y_num );
        tvec<double> z = fn_tvec_init_g <double> ( z_num );
        tvec<double> density     = fn_tvec_init_g <double> (xlen*y_num*z_num);
        density.row = xlen; density.col = y_num*z_num;
        
        /* obtain uniform dispersion of y- and z- diretion */
        numBlocks = (y_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (y.val, y_start, y_range, y_num);
        numBlocks = (z_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (z.val, z_start, z_range, z_num);
                                        
        numBlocks = (xlen*y_num*z_num + blockSize - 1) / blockSize;
        kernel_disp_bulk_xLG_dendity <<<numBlocks, blockSize>>> ( density.val, 
                                                                sbulkparam->sfftv->rhoCplx.val, 
                                                                sbulkparam->sfftv->projPlane.val,
                                                                x.val,
                                                                y.val,
                                                                z.val,
                                                                xlen, y_num, z_num, cplxDofs, dimPhy );
        char saveStr[FILELEN];
        sprintf(saveStr, "bulk%d_xUniform_density.dat", sbulkparam->sflag);
        fn_Dtvec_save ( density, saveStr );                                 

        /* free */
        fn_tvec_free_g <double> ( y );
        fn_tvec_free_g <double> ( z );
        fn_tvec_free_g <double> ( density );
    }
    else
        printf("dimPhy = %d is not supported!\n", dimPhy);

    fn_tvec_free_g <double> ( x );

    checkCudaErrors( cudaDeviceSynchronize() );
	timer.pause();
	if ( sbulkparam->sflag == 1 )
		printf("\n===> Output plotted data (density of left bulk phase with uniform x points): ");
	else if ( sbulkparam->sflag == 2 )
		printf("\n===> Output plotted data (density of right bulk phase with uniform x points): ");
	printf("%f seconds\n\n", timer.get_current_time());
}



void fn_disp_bulk_xLG_density (    stu_bulk_param		*sbulkparam, 
								    stu_system_param	*ssysparam )
{
    /* parameters; */
	int		nd		= sbulkparam->sbndv->nd;
	int		xlen	= sbulkparam->sbndv->xlen;
	int    cplxDofs = sbulkparam->sbndv->cplxDofs;
    int     dimPhy  = sbulkparam->dimPhy;
	double 	y_start = ssysparam->y_start;
	double 	z_start = ssysparam->z_start;
	double	y_range = ssysparam->y_range;
	double	z_range = ssysparam->z_range;
	int		y_num	= ssysparam->y_num;
	int		z_num	= ssysparam->z_num;

    checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

    if (dimPhy == 2)
    {
        /* GPU memory */
        tvec<double> y = fn_tvec_init_g <double> ( y_num );
        tvec<double> density     = fn_tvec_init_g <double> (xlen*y_num);
        density.row = xlen; density.col = y_num;
        
        /* obtain uniform dispersion of y- and z- diretion */
        int blockSize = 256;
        int numBlocks = (y_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (y.val, y_start, y_range, y_num);
                                        
        numBlocks = (xlen*y_num + blockSize - 1) / blockSize;
        kernel_disp_bulk_xLG_dendity <<<numBlocks, blockSize>>> ( density.val, 
                                                                sbulkparam->sfftv->rhoCplx.val, 
                                                                sbulkparam->sfftv->projPlane.val,
                                                                ssysparam->sGJPv->x.val,
                                                                y.val,
                                                                xlen, y_num, cplxDofs, dimPhy );
        char saveStr[FILELEN];
        sprintf(saveStr, "bulk%d_xLG_density.dat", sbulkparam->sflag);
        fn_Dtvec_save ( density, saveStr );

        /* free */
        fn_tvec_free_g <double> ( y );
        fn_tvec_free_g <double> ( density );
    }
    else if (dimPhy == 3)
    {
        /* GPU memory */
        tvec<double> y = fn_tvec_init_g <double> ( y_num );
        tvec<double> z = fn_tvec_init_g <double> ( z_num );
        tvec<double> density     = fn_tvec_init_g <double> (xlen*y_num*z_num);
        density.row = xlen; density.col = y_num*z_num;
        
        /* obtain uniform dispersion of y- and z- diretion */
        int blockSize = 256;
        int numBlocks = (y_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (y.val, y_start, y_range, y_num);
        numBlocks = (z_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (z.val, z_start, z_range, z_num);
                                        
        numBlocks = (xlen*y_num*z_num + blockSize - 1) / blockSize;
        kernel_disp_bulk_xLG_dendity <<<numBlocks, blockSize>>> ( density.val, 
                                                                sbulkparam->sfftv->rhoCplx.val, 
                                                                sbulkparam->sfftv->projPlane.val,
                                                                ssysparam->sGJPv->x.val,
                                                                y.val,
                                                                z.val,
                                                                xlen, y_num, z_num, cplxDofs, dimPhy );
        char saveStr[FILELEN];
        sprintf(saveStr, "bulk%d_xLG_density.dat", sbulkparam->sflag);
        fn_Dtvec_save ( density, saveStr );

        /* free */
        fn_tvec_free_g <double> ( y );
        fn_tvec_free_g <double> ( z );
        fn_tvec_free_g <double> ( density );
    }
    else
        printf("dimPhy = %d is not supported!\n", dimPhy);

    checkCudaErrors( cudaDeviceSynchronize() );
	timer.pause();
	if ( sbulkparam->sflag == 1 )
		printf("\n===> Output plotted data (density of left bulk phase with Legendre-Gauss x points): ");
	else if ( sbulkparam->sflag == 2 )
		printf("\n===> Output plotted data (density of right bulk phase with Legendre-Gauss x points): ");
	printf("%f seconds\n\n", timer.get_current_time());
}


__global__ void kernel_disp_bulk_xLG_dendity (   double *density,
                                                cufftDoubleComplex *rhoCplx,
                                                double             *projPlane,
                                                double              *x,
                                                double              *y,
                                                int                 xlen,
                                                int                 y_num,
                                                int                 cplxDofs,
                                                int                 dimPhy )
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < xlen*y_num)
    {
        int i   = (idx/y_num)%xlen;     // x_i
        int j   = idx%y_num;            // y_j;
        
        double tmp;
        double atmp = 0.0;
        for ( int jj=0; jj<cplxDofs; jj++)
        {
            tmp = projPlane[jj*dimPhy + 0]*x[i] + projPlane[jj*dimPhy + 1]*y[j];
            atmp += rhoCplx[jj].x * cos(tmp) - rhoCplx[jj].y * sin(tmp);
        }
        density[idx] = atmp;
    }
}


__global__ void kernel_disp_bulk_xLG_dendity (   double *density,
                                                cufftDoubleComplex *rhoCplx,
                                                double             *projPlane,
                                                double              *x,
                                                double              *y,
                                                double              *z,
                                                int                 xlen,
                                                int                 y_num,
                                                int                 z_num,
                                                int                 cplxDofs,
                                                int                 dimPhy )
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < xlen*y_num*z_num)
    {
        int i   = (idx/(y_num*z_num))%xlen;     // x_i
        int j   = (idx/z_num)%y_num;            // y_j;
        int k   = idx % z_num;                  // z_k;
        
        double tmp;
        double atmp = 0.0;
        for ( int jj=0; jj<cplxDofs; jj++)
        {
            tmp = projPlane[jj*dimPhy + 0]*x[i] + projPlane[jj*dimPhy + 1]*y[j] + projPlane[jj*dimPhy + 2]*z[k];
            atmp += rhoCplx[jj].x * cos(tmp) - rhoCplx[jj].y * sin(tmp);
        }
        density[idx] = atmp;
    }
}


/**
 * 
 * 
 * 
 */
void fn_disp_bulk_GJP_density ( stu_bulk_param		*sbulkparam, 
								stu_system_param	*ssysparam)
{
    /* parameters; */
	int		nd		= sbulkparam->sbndv->nd;
	int		xlen	= sbulkparam->sbndv->xlen;
	int    cplxDofs = sbulkparam->sbndv->cplxDofs;
    int     dimPhy  = sbulkparam->dimPhy;
	double 	y_start = ssysparam->y_start;
	double 	z_start = ssysparam->z_start;
	double	y_range = ssysparam->y_range;
	double	z_range = ssysparam->z_range;
	int		y_num	= ssysparam->y_num;
	int		z_num	= ssysparam->z_num;

    checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

    /* Ju + p */
    tvec<cufftDoubleComplex> rhoCplx     = fn_tvec_init_g <cufftDoubleComplex> (xlen*cplxDofs);
    cuDoubleComplex alpha = {1.0, 0.0};
	cuDoubleComplex beta  = {1.0, 0.0};
    checkCudaErrors( cudaMemcpy(    rhoCplx.val, sbulkparam->sbndv->d0bnd.val, 
                                    xlen*cplxDofs*sizeof(cufftDoubleComplex), cudaMemcpyDeviceToDevice) );
    checkCudaErrors( cublasZgemm(   sbulkparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, cplxDofs, xlen, nd, 
								    &alpha, sbulkparam->sbndv->rhoJCplx.val, cplxDofs, ssysparam->sGJPv->d0JJ_Z.val, nd, 
								    &beta, rhoCplx.val, cplxDofs) );
    char saveStr[FILELEN];
    sprintf(saveStr, "bulk%d_GJP_rhoCplx.dat", sbulkparam->sflag);    
    fn_Ztvec_save ( rhoCplx, saveStr );
    
    if (dimPhy == 2)
    {
        /* GPU memory */
        tvec<double> y = fn_tvec_init_g <double> ( y_num );
        tvec<double> density     = fn_tvec_init_g <double> (xlen*y_num);
        density.row = xlen; density.col = y_num;
        
        /* obtain uniform dispersion of y- and z- diretion */
        int blockSize = 256;
        int numBlocks = (y_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (y.val, y_start, y_range, y_num);
                                        
        numBlocks = (xlen*y_num + blockSize - 1) / blockSize;
        kernel_disp_bulk_GJP_dendity <<<numBlocks, blockSize>>> ( density.val, 
                                                                rhoCplx.val, 
                                                                sbulkparam->sfftv->projPlane.val,
                                                                y.val,
                                                                xlen, y_num, cplxDofs, dimPhy );
        sprintf(saveStr, "bulk%d_GJP_density.dat", sbulkparam->sflag);
        fn_Dtvec_save ( density, saveStr );

        /* free */
        fn_tvec_free_g <double> ( y );
        fn_tvec_free_g <double> ( density );
    }
    else if (dimPhy == 3)
    {
        /* GPU memory */
        tvec<double> y = fn_tvec_init_g <double> ( y_num );
        tvec<double> z = fn_tvec_init_g <double> ( z_num );
        tvec<double> density     = fn_tvec_init_g <double> (xlen*y_num*z_num);
        density.row = xlen; density.col = y_num*z_num;
        
        /* obtain uniform dispersion of y- and z- diretion */
        int blockSize = 256;
        int numBlocks = (y_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (y.val, y_start, y_range, y_num);
        numBlocks = (z_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (z.val, z_start, z_range, z_num);
                                        
        numBlocks = (xlen*y_num*z_num + blockSize - 1) / blockSize;
        kernel_disp_bulk_GJP_dendity <<<numBlocks, blockSize>>> ( density.val, 
                                                                rhoCplx.val, 
                                                                sbulkparam->sfftv->projPlane.val,
                                                                y.val,
                                                                z.val,
                                                                xlen, y_num, z_num, cplxDofs, dimPhy );
        sprintf(saveStr, "bulk%d_GJP_density.dat", sbulkparam->sflag);
        fn_Dtvec_save ( density, saveStr );

        /* free */
        fn_tvec_free_g <double> ( y );
        fn_tvec_free_g <double> ( z );
        fn_tvec_free_g <double> ( density );
    }
    else
        printf("dimPhy = %d is not supported!\n", dimPhy);

    fn_tvec_free_g <cufftDoubleComplex> ( rhoCplx );

    checkCudaErrors( cudaDeviceSynchronize() );
	timer.pause();
	if ( sbulkparam->sflag == 1 )
		printf("\n===> Output plotted data (density of left bulk phase in the GJP space): ");
	else if ( sbulkparam->sflag == 2 )
		printf("\n===> Output plotted data (density of right bulk phase in the GJP space): ");
	printf("%f seconds\n\n", timer.get_current_time());
}

__global__ void kernel_disp_bulk_GJP_dendity (   double *density,
                                                cufftDoubleComplex *rhoCplx,
                                                double             *projPlane,
                                                double              *y,
                                                int                 xlen,
                                                int                 y_num,
                                                int                 cplxDofs,
                                                int                 dimPhy )
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < xlen*y_num)
    {
        int i   = (idx/y_num)%xlen;     // x_i
        int j   = idx%y_num;            // y_j;
        
        double tmp;
        double atmp = 0.0;
        for ( int jj=0; jj<cplxDofs; jj++)
        {
            tmp = projPlane[jj*dimPhy + 1]*y[j];
            atmp += rhoCplx[i*cplxDofs+jj].x * cos(tmp) - rhoCplx[i*cplxDofs+jj].y * sin(tmp);
        }
        density[idx] = atmp;
    }
}


__global__ void kernel_disp_bulk_GJP_dendity (   double *density,
                                                cufftDoubleComplex *rhoCplx,
                                                double             *projPlane,
                                                double              *y,
                                                double              *z,
                                                int                 xlen,
                                                int                 y_num,
                                                int                 z_num,
                                                int                 cplxDofs,
                                                int                 dimPhy )
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < xlen*y_num*z_num)
    {
        int i   = (idx/(y_num*z_num))%xlen;     // x_i
        int j   = (idx/z_num)%y_num;            // y_j;
        int k   = idx % z_num;                  // z_k;
        
        double tmp;
        double atmp = 0.0;
        for ( int jj=0; jj<cplxDofs; jj++)
        {
            tmp = projPlane[jj*dimPhy + 1]*y[j] + projPlane[jj*dimPhy + 2]*z[k];
            atmp += rhoCplx[i*cplxDofs+jj].x * cos(tmp) - rhoCplx[i*cplxDofs+jj].y * sin(tmp);
        }
        density[idx] = atmp;
    }
}

/*
 * \brief	display density of bulk phases after projecting to the space of GJPs;
 *
 * \param	rhoJCplx:		coefficients in the common space;
 * \param	sbulkparam:		structure body for bulk phase;
 * \param	ssysparam:		structure body for the interface system;
 *							including some plotting parameters and sGJPv;
 */
void fn_disp_bulk_common_density (	stu_bulk_param		*sbulkparam, 
									stu_system_param	*ssysparam )
{
    /* parameters; */
	int		nd		= sbulkparam->srebndv->nd;
	int		xlen	= sbulkparam->srebndv->xlen;
	int    cplxDofs = sbulkparam->srebndv->cplxDofs;
    int     dimPhy  = ssysparam->dimRePhy;
	double 	y_start = ssysparam->y_start;
	double 	z_start = ssysparam->z_start;
	double	y_range = ssysparam->y_range;
	double	z_range = ssysparam->z_range;
	int		y_num	= ssysparam->y_num;
	int		z_num	= ssysparam->z_num;

    checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

    /* Ju + p */
    tvec<cufftDoubleComplex> rhoCplx     = fn_tvec_init_g <cufftDoubleComplex> (xlen*cplxDofs);
    cuDoubleComplex alpha = {1.0, 0.0};
	cuDoubleComplex beta  = {1.0, 0.0};
    checkCudaErrors( cudaMemcpy(    rhoCplx.val, sbulkparam->srebndv->d0bnd.val, 
                                    xlen*cplxDofs*sizeof(cufftDoubleComplex), cudaMemcpyDeviceToDevice) );
    checkCudaErrors( cublasZgemm(   sbulkparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, cplxDofs, xlen, nd, 
								    &alpha, sbulkparam->srebndv->rhoJCplx.val, cplxDofs, ssysparam->sGJPv->d0JJ_Z.val, nd, 
								    &beta, rhoCplx.val, cplxDofs) );
    char saveStr[FILELEN];
    sprintf(saveStr, "bulk%d_CommonFourGJP_rhoCplx.dat", sbulkparam->sflag);    
    fn_Ztvec_save ( rhoCplx, saveStr );

    if (dimPhy == 1)
    {
        /* GPU memory */
        tvec<double> y = fn_tvec_init_g <double> ( y_num );
        tvec<double> density     = fn_tvec_init_g <double> (xlen*y_num);
        density.row = xlen; density.col = y_num;
        
        /* obtain uniform dispersion of y- and z- diretion */
        int blockSize = 256;
        int numBlocks = (y_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (y.val, y_start, y_range, y_num);
                                        
        numBlocks = (xlen*y_num + blockSize - 1) / blockSize;
        kernel_disp_sys_dendity <<<numBlocks, blockSize>>> ( density.val, 
                                                            ssysparam->sfftv->rhoCplx.val, 
                                                            ssysparam->sfftv->projPlane.val,
                                                            y.val,
                                                            xlen, y_num, cplxDofs, dimPhy );
        char saveStr[FILELEN];
        sprintf(saveStr, "bulk%d_CommonFourGJP_density.dat", sbulkparam->sflag);
        fn_Dtvec_save ( density, saveStr );                                 

        /* free */
        fn_tvec_free_g <double> ( y );
        fn_tvec_free_g <double> ( density );
    }
    else if (dimPhy==2)
    {
        tvec<double> y = fn_tvec_init_g <double> ( y_num );
        tvec<double> z = fn_tvec_init_g <double> ( z_num );
        
        tvec<double> density     = fn_tvec_init_g <double> (xlen*y_num*z_num);
        density.row = xlen; density.col = y_num*z_num;
        
        /* obtain uniform dispersion of y- and z- diretion */
        int blockSize = 256;
        int numBlocks = (y_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (y.val, y_start, y_range, y_num);
        numBlocks = (z_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (z.val, z_start, z_range, z_num);
        
        numBlocks = (xlen*y_num*z_num + blockSize - 1) / blockSize;
        kernel_disp_sys_dendity <<<numBlocks, blockSize>>> ( density.val, 
                                                            rhoCplx.val, 
                                                            ssysparam->sfftv->projPlane.val,
                                                            y.val,
                                                            z.val,
                                                            xlen, y_num, z_num, cplxDofs, dimPhy );

        char saveStr[FILELEN];
        sprintf(saveStr, "bulk%d_CommonFourGJP_density.dat", sbulkparam->sflag);
        fn_Dtvec_save ( density, saveStr );

        fn_tvec_free_g <double> ( y );
        fn_tvec_free_g <double> ( z );
        fn_tvec_free_g <double> ( density );
    }
    else
        printf("dimPhy = %d is not supported!\n", dimPhy);
        
    fn_tvec_free_g <cufftDoubleComplex> ( rhoCplx );

    checkCudaErrors( cudaDeviceSynchronize() );
	timer.pause();
	if ( sbulkparam->sflag == 1 )
		printf("\n===> Output plotted data (density of left bulk phase int the common space): ");
	else if ( sbulkparam->sflag == 2 )
		printf("\n===> Output plotted data (density of right bulk phase in the common space): ");
	printf("%f seconds\n\n", timer.get_current_time());

}



/*
 * \brief	display density of the interfce system;
 *
 * \param	rhoJCplx:		coefficients of the interface system;
 * \param	ssysparam:		structure body for the interface system;
 *							including some plotting parameters and sGJPv;
 */
void fn_disp_system_density		(	stu_system_param		*ssysparam,
                                    int                     endName )
{
	/* parameters; */
	int		nd		= ssysparam->scbndv->nd;
	int		xlen	= ssysparam->scbndv->xlen;
	int    cplxDofs = ssysparam->scbndv->cplxDofs;
    int     dimPhy  = ssysparam->dimRePhy;
	double 	y_start = ssysparam->y_start;
	double 	z_start = ssysparam->z_start;
	double	y_range = ssysparam->y_range;
	double	z_range = ssysparam->z_range;
	int		y_num	= ssysparam->y_num;
	int		z_num	= ssysparam->z_num;

    checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

    /* Ju + p */
    cuDoubleComplex alpha = {1.0, 0.0};
    cuDoubleComplex beta  = {1.0, 0.0};
    checkCudaErrors( cudaMemcpy(    ssysparam->sfftv->rhoCplx.val, ssysparam->scbndv->d0bnd.val, 
                                    xlen*cplxDofs*sizeof(cufftDoubleComplex), cudaMemcpyDeviceToDevice) );
    checkCudaErrors( cublasZgemm(   ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, cplxDofs, xlen, nd, 
                                    &alpha, ssysparam->scbndv->rhoJCplx.val, cplxDofs, ssysparam->sGJPv->d0JJ_Z.val, nd, 
                                    &beta, ssysparam->sfftv->rhoCplx.val, cplxDofs) );

    if (dimPhy == 1)
    {
        /* GPU memory */
        tvec<double> y = fn_tvec_init_g <double> ( y_num );
        tvec<double> density     = fn_tvec_init_g <double> (xlen*y_num);
        density.row = xlen; density.col = y_num;
        
        /* obtain uniform dispersion of y- and z- diretion */
        int blockSize = 256;
        int numBlocks = (y_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (y.val, y_start, y_range, y_num);
                                        
        numBlocks = (xlen*y_num + blockSize - 1) / blockSize;
        kernel_disp_sys_dendity <<<numBlocks, blockSize>>> ( density.val, 
                                                            ssysparam->sfftv->rhoCplx.val, 
                                                            ssysparam->sfftv->projPlane.val,
                                                            y.val,
                                                            xlen, y_num, cplxDofs, dimPhy );
        char saveStr[FILELEN];
        sprintf(saveStr, "sys_density_%d.dat", endName);
        fn_Dtvec_save ( density, saveStr );

        /* free */
        fn_tvec_free_g <double> ( y );
        fn_tvec_free_g <double> ( density );
    }
    else if (dimPhy == 2)
    {
        /* GPU memory */
        tvec<double> y = fn_tvec_init_g <double> ( y_num );
        tvec<double> z = fn_tvec_init_g <double> ( z_num );
        tvec<double> density     = fn_tvec_init_g <double> (xlen*y_num*z_num);
        density.row = xlen; density.col = y_num*z_num;
        
        /* obtain uniform dispersion of y- and z- diretion */
        int blockSize = 256;
        int numBlocks = (y_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (y.val, y_start, y_range, y_num);
        numBlocks = (z_num + blockSize - 1) / blockSize;
        kernel_uniform_dispersion <<<numBlocks, blockSize>>> (z.val, z_start, z_range, z_num);
                                        
        numBlocks = (xlen*y_num*z_num + blockSize - 1) / blockSize;
        kernel_disp_sys_dendity <<<numBlocks, blockSize>>> ( density.val, 
                                                            ssysparam->sfftv->rhoCplx.val, 
                                                            ssysparam->sfftv->projPlane.val,
                                                            y.val,
                                                            z.val,
                                                            xlen, y_num, z_num, cplxDofs, dimPhy );
        char saveStr[FILELEN];
        sprintf(saveStr, "sys_density_%d.dat", endName);
        fn_Dtvec_save ( density, saveStr );

        /* free */
        fn_tvec_free_g <double> ( y );
        fn_tvec_free_g <double> ( z );
        fn_tvec_free_g <double> ( density );
    }
    else
        printf("dimPhy = %d is not supported!\n", dimPhy);

    if (endName == 0 || endName == -1)
    {                                     
        char saveStr[FILELEN];
        sprintf(saveStr, "sys_rhoJCplx_%d.dat", endName);
        ssysparam->scbndv->rhoJCplx.row = nd;			ssysparam->scbndv->rhoJCplx.col = cplxDofs;
        fn_Ztvec_save ( ssysparam->scbndv->rhoJCplx, saveStr );
        sprintf(saveStr, "sys_rhoCplx_%d.dat", endName);
        ssysparam->sfftv->rhoCplx.row = xlen;			ssysparam->sfftv->rhoCplx.col = cplxDofs;
        fn_Ztvec_save ( ssysparam->sfftv->rhoCplx, saveStr );
        if (endName == 0)
        {
            fn_Dtvec_save ( ssysparam->sfftv->projPlane, "sys_projPlane.dat" );
            fn_Dtvec_save ( ssysparam->sfftv->Gsquare, "sys_Gsquare.dat" );
        }
    }

    checkCudaErrors( cudaDeviceSynchronize() );
	timer.pause();
	printf("\n===> Output plotted data (density of interface system): ");
	printf("%f seconds\n\n", timer.get_current_time());
}


__global__ void kernel_disp_sys_dendity (   double *density,
                                            cufftDoubleComplex *rhoCplx,
                                            double             *projPlane,
                                            double              *y,
                                            double              *z,
                                            int                 xlen,
                                            int                 y_num,
                                            int                 z_num,
                                            int                 cplxDofs,
                                            int                 dimPhy )
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < xlen*y_num*z_num)
    {
        int i   = (idx/(y_num*z_num))%xlen;     // x_i
        int j   = (idx/z_num)%y_num;            // y_j;
        int k   = idx % z_num;                  // z_k;
        
        double tmp;
        double atmp = 0.0;
        // double btmp = 0.0;
        for ( int jj=0; jj<cplxDofs; jj++)
        {
            tmp = projPlane[jj*dimPhy + 0]*y[j] + projPlane[jj*dimPhy + 1]*z[k];
            atmp += rhoCplx[i*cplxDofs+jj].x * cos(tmp) - rhoCplx[i*cplxDofs+jj].y * sin(tmp);
            // btmp += rhoCplx[i*cplxDofs+jj].y * cos(tmp) + rhoCplx[i*cplxDofs+jj].x * sin(tmp);
        }
        density[idx] = atmp;
        // density[idx].y = btmp;
    }
}

__global__ void kernel_disp_sys_dendity (   double *density,
                                            cufftDoubleComplex *rhoCplx,
                                            double             *projPlane,
                                            double              *y,
                                            int                 xlen,
                                            int                 y_num,
                                            int                 cplxDofs,
                                            int                 dimPhy )
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < xlen*y_num)
    {
        int i   = (idx/y_num)%xlen;     // x_i
        int j   = idx%y_num;            // y_j;
        
        double tmp;
        double atmp = 0.0;
        for ( int jj=0; jj<cplxDofs; jj++)
        {
            tmp = projPlane[jj*dimPhy + 0]*y[j];
            atmp += rhoCplx[i*cplxDofs+jj].x * cos(tmp) - rhoCplx[i*cplxDofs+jj].y * sin(tmp);
        }
        density[idx] = atmp;
    }
}



__global__ void kernel_uniform_dispersion ( double  *src,
                                            double  start,
                                            double  range,
                                            int     len )
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    double step_size = range/len;
    if (idx < len)
    {
        src[idx] = start + idx*step_size;
    }
}


void fn_disp_system_density_x0		(	stu_system_param		*ssysparam,
                                        int                     endName )
{
	/* parameters; */
	int		nd		= ssysparam->scbndv->nd;
	int		xlen	= ssysparam->scbndv->xlen;
	int    cplxDofs = ssysparam->scbndv->cplxDofs;
    int     dimPhy  = ssysparam->dimRePhy;
	double 	y_start = ssysparam->y_start;
	double 	z_start = ssysparam->z_start;
	double	y_range = ssysparam->y_range;
	double	z_range = ssysparam->z_range;
	int		y_num	= ssysparam->y_num;
	int		z_num	= ssysparam->z_num;

    checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

    /* GPU memory */
	tvec<double> y = fn_tvec_init_g <double> ( y_num );
    tvec<double> z = fn_tvec_init_g <double> ( z_num );
    tvec<double> density     = fn_tvec_init_g <double> (y_num*z_num);
    density.row = 1; density.col = y_num*z_num;
    
    /* obtain uniform dispersion of y- and z- diretion */
    int blockSize = 256;
    int numBlocks = (y_num + blockSize - 1) / blockSize;
    kernel_uniform_dispersion <<<numBlocks, blockSize>>> (y.val, y_start, y_range, y_num);
    numBlocks = (z_num + blockSize - 1) / blockSize;
    kernel_uniform_dispersion <<<numBlocks, blockSize>>> (z.val, z_start, z_range, z_num);
    
    /* Ju + p */
    cuDoubleComplex alpha = {1.0, 0.0};
	cuDoubleComplex beta  = {1.0, 0.0};
    checkCudaErrors( cudaMemcpy(    ssysparam->sfftv->rhoCplx.val, ssysparam->scbndv->d0bnd.val, 
                                    xlen*cplxDofs*sizeof(cufftDoubleComplex), cudaMemcpyDeviceToDevice) );
    checkCudaErrors( cublasZgemm(   ssysparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, cplxDofs, xlen, nd, 
								    &alpha, ssysparam->scbndv->rhoJCplx.val, cplxDofs, ssysparam->sGJPv->d0JJ_Z.val, nd, 
								    &beta, ssysparam->sfftv->rhoCplx.val, cplxDofs) );
                                    

    numBlocks = (y_num*z_num + blockSize - 1) / blockSize;
    kernel_disp_sys_dendity_x0 <<<numBlocks, blockSize>>> ( density.val, 
                                                            ssysparam->sfftv->rhoCplx.val, 
                                                            ssysparam->sfftv->projPlane.val,
                                                            y.val,
                                                            z.val,
                                                            xlen, y_num, z_num, cplxDofs, dimPhy );
                                                        
    fn_Dtvec_save ( y, "y.dat" );
    fn_Dtvec_save ( z, "z.dat" );
    fn_Dtvec_save ( ssysparam->sfftv->projPlane, "sys_projPlane.dat" );

    char saveStr[FILELEN];
    sprintf(saveStr, "sys_rhoJCplx_%d.dat", endName);
    ssysparam->scbndv->rhoJCplx.row = nd;			ssysparam->scbndv->rhoJCplx.col = cplxDofs;
    fn_Ztvec_save ( ssysparam->scbndv->rhoJCplx, saveStr );
    sprintf(saveStr, "sys_rhoCplx_%d.dat", endName);
    ssysparam->sfftv->rhoCplx.row = xlen;			ssysparam->sfftv->rhoCplx.col = cplxDofs;
    fn_Ztvec_save ( ssysparam->sfftv->rhoCplx, saveStr );
	sprintf(saveStr, "sys_density_%d.dat", endName);
	fn_Dtvec_save ( density, saveStr );

    /* free */
    fn_tvec_free_g <double> ( y );
    fn_tvec_free_g <double> ( z );
    fn_tvec_free_g <double> ( density );

    checkCudaErrors( cudaDeviceSynchronize() );
	timer.pause();
	printf("\n===> Output plotted data (density of interface system): ");
	printf("%f seconds\n\n", timer.get_current_time());
}


__global__ void kernel_disp_sys_dendity_x0 (    double *density,
                                                cufftDoubleComplex *rhoCplx,
                                                double             *projPlane,
                                                double              *y,
                                                double              *z,
                                                int                 xlen,
                                                int                 y_num,
                                                int                 z_num,
                                                int                 cplxDofs,
                                                int                 dimPhy )
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < y_num*z_num)
    {
        int i   = (xlen+1)/2;                   // x0;
        int j   = (idx/z_num)%y_num;            // y_j;
        int k   = idx % z_num;                  // z_k;
        
        double tmp;
        double atmp = 0.0;
        // double btmp = 0.0;
        for ( int jj=0; jj<cplxDofs; jj++)
        {
            tmp = projPlane[jj*dimPhy + 0]*y[j] + projPlane[jj*dimPhy + 1]*z[k];
            atmp += rhoCplx[i*cplxDofs+jj].x * cos(tmp) - rhoCplx[i*cplxDofs+jj].y * sin(tmp);
            // btmp += rhoCplx[i*cplxDofs+jj].y * cos(tmp) + rhoCplx[i*cplxDofs+jj].x * sin(tmp);
        }
        density[idx] = atmp;
        // density[idx].y = btmp;
    }
}
