/*! \file	BasicOperators.cpp
 *
 *  \brief	Basic operators;
 *
 */


#include "Head.h"
#include "Data.h"
#include "DataOperators.h"
#include "Functs.h"



/**
 * \brief	Maximal absolute value;
 */
double normRealInfty ( double *src, int n )
{
    double tmp;
    double rslt = 0.0;
    for (int i = 0; i < n; i++)
    {
        tmp = fabs(src[i]);
        rslt = (rslt > tmp ? rslt : tmp);
    }
    return rslt;
}

/**
 * \brief	Maximal absolute value of an integer matrix;
 */
int fn_max_abs ( int **src, int row, int col )
{
	int tmp, rslt = 0;
	for ( int i = 0; i < row; i++ )
	{
		for ( int j = 0; j < col; j++ )
		{
			tmp = fabs(src[i][j]);
			rslt = ( rslt > tmp ? rslt : tmp );
		}
	}
	return rslt;
}

/**
 * \brief	Define the sort rule;
 */
bool fn_compare (stu_sort a, stu_sort b)
{
	return a.val < b.val;	// increase;
}

/**
 * \brief	Set zero of a 'tvec' vector;
 */
void fn_tvec_setZero_complex_c ( tvec<cufftDoubleComplex> src )
{
	for ( int i = 0; i < src.len; i++ )
		src.val[i].x = 0, src.val[i].y = 0;
}

/**
 * \brief	print matrix;
 *
 * \param	src:		Printing matrix;
 *
 */
void fn_matrix_print ( tvec<double> src )
{
	int row = src.row;
	int col = src.col;

	double *src_h = (double*)malloc( sizeof(double) * row * col );
	checkCudaErrors( cudaMemcpy( src_h, src.val, sizeof(double) * row*col, cudaMemcpyDeviceToHost ) );
	
	for ( int i = 0; i < row; i++ )
	{
		printf("\t");
		for ( int j = 0; j < col; j++ )
			printf("\t% .15f", src_h[i*col+j]);
		printf("\n");
	}
}



/**
 * \brief	Set zero for a complex value;
 */
void fn_complex_setZero ( fftw_complex rslt )
{
	rslt[0] = 0.0; rslt[1] = 0.0;
}


/**
 * \brief	Maximal absolute value of a complex 'tvec' vector;
 */
double fn_tvec_maxAbs_complex ( tvec<fftw_complex> src )
{
	double tmp;
	double rslt = 0.0;
	for ( int i = 0; i < src.len; i++ )
	{
		tmp = fn_complex_abs ( src.val[i] );
		rslt = (rslt > tmp ? rslt : tmp);
	}
	return rslt;
}

/**
 * \brief	Absolute value for a complex value;
 */
double fn_complex_abs ( fftw_complex src )
{
	double rslt;
	rslt = src[0]*src[0] + src[1]*src[1];
	return sqrt( rslt );
}


/**
 * \brief	The multiplying result of a complex 'tvec' vector and a double value;
 */
void fn_tvec_constMultiply_complex		(	tvec<fftw_complex>		src,
												double				a )
{
	for ( int i = 0; i < src.len; i++ )
	{
		src.val[i][0] *= a;
		src.val[i][1] *= a;
	}
}


/**
 * \brief max of double tvec
 * \param tvec<double> src
 * \return max of src
 */
double fn_Dtvec_max ( tvec<double> src )
{
	int n = src.len;

	// Cpoy inputData to tmp
	double *tmp;
	checkCudaErrors( cudaMalloc( (void**)&tmp, sizeof(double)*n ) );
	checkCudaErrors( cudaMemcpy( tmp, src.val, sizeof(double)*n, cudaMemcpyDeviceToDevice ) );

	// Find max
	while ( n>1 ){
		int n1 = (n-1)/256 + 1;
		kernel_reduceMaxD <<<n1, 256, 512*sizeof(double)>>> (tmp, n);
		n = n1;
	}

	double res;
	checkCudaErrors( cudaMemcpy( &res, tmp, sizeof(double)*1, cudaMemcpyDeviceToHost ) );
	checkCudaErrors( cudaFree( tmp ) );
	return res;
}

__global__ void kernel_reduceMaxD ( double *idata, int n )
{
	extern __shared__ double sdata[];
    // each thread loads one element from global to shared mem
    // tid = 0 ~ 1023
    unsigned int tid = threadIdx.x;
    // i = 0 ~ (n-1)
    unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
    // sdata
    if(i<n){
        sdata[tid] = idata[i];
    }else{
        sdata[tid] = 0.0;
    }
    __syncthreads();
    // do reduction in shared mem
    // s=512, tid=0~511; s=256, tid=0~255
    for (unsigned int s=blockDim.x/2; s>0; s>>=1) {
        if (tid < s) {
            sdata[tid] = max( fabs(sdata[tid]), fabs(sdata[tid + s]) );
        }
        __syncthreads();
    }
    // write result for this block to global mem
    if (tid == 0){ 
        idata[blockIdx.x] = sdata[0];
    }
}


/**
 * \brief max of double tvec
 * \param tvec<double> src
 * \return max of src
 */
double fn_Ztvec_maxAbs ( tvec<cufftDoubleComplex> src )
{
	tvec<double> srcAbs = fn_tvec_init_g <double> (src.len);
	int blockSize = 256;
    int numBlocks = (src.len + blockSize - 1) / blockSize;
	kernel_obt_Ztvec_abs <<<numBlocks, blockSize>>> ( src.val, srcAbs.val, src.len );
	double res = fn_Dtvec_max ( srcAbs );
	fn_tvec_free_g <double> ( srcAbs );
	return res;
}

__global__ void kernel_obt_Ztvec_abs ( 	cufftDoubleComplex 	*src,
										double				*srcAbs,
										int					len )
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if ( idx < len )
		srcAbs[idx] = sqrt( src[idx].x*src[idx].x + src[idx].y*src[idx].y );
}

/**
 * \brief 
 */
void fn_Itvec_setValue ( tvec<int> src, int value )
{
	int blockSize = 256;
    int numBlocks = (src.len + blockSize - 1) / blockSize;
    kernel_Itvec_setValue <<<numBlocks, blockSize>>> (src.val, src.len, value);
}

__global__ void kernel_Itvec_setValue (	int 	*src,
										int		len,
										int		value )
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if ( idx < len )
		src[idx] = value;
}


/**
 * \brief 
 */
void fn_Dtvec_setValue ( tvec<double> src, double value )
{
	int blockSize = 256;
    int numBlocks = (src.len + blockSize - 1) / blockSize;
    kernel_Dtvec_setValue <<<numBlocks, blockSize>>> (src.val, src.len, value);
}

__global__ void kernel_Dtvec_setValue (	double *src,
										int		len,
										double	value )
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if ( idx < len )
		src[idx] = value;
}


__global__ void kernel_Dtvec_setValue_Pos (double *src, int pos, double value)
{
    src[pos] = value;
}


void fn_Dtvec_setDiagValue (tvec<double> src, double value)
{
	int blockSize = 256;
    int numBlocks = (src.col + blockSize - 1) / blockSize;
    kernel_Dtvec_setDiagValue <<<numBlocks, blockSize>>> (src.val, src.col, value);
}

__global__ void kernel_Dtvec_setDiagValue (double *src, int col, double value)
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if ( idx < col )
		src[idx*col+idx] = value;
}


void fn_Dtvec_addDiagValue (tvec<double> src, double value)
{
	int blockSize = 256;
    int numBlocks = (src.col + blockSize - 1) / blockSize;
    kernel_Dtvec_addDiagValue <<<numBlocks, blockSize>>> (src.val, src.col, value);
}

__global__ void kernel_Dtvec_addDiagValue (double *src, int col, double value)
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if ( idx < col )
		src[idx*col+idx] += value;
}



/**
 * \brief 
 */
void fn_Dtvec_order ( tvec<double> src, tvec<double> rslt, int order )
{
	int blockSize = 256;
    int numBlocks = (src.len + blockSize - 1) / blockSize;
    kernel_Dtvec_order <<<numBlocks, blockSize>>> (src.val, rslt.val, src.len, order);
}

__global__ void kernel_Dtvec_order (	double 	*src,
										double	*rslt,
										int		len,
										int		order )
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if ( idx < len )
		rslt[idx] = pow(src[idx], order);
}


/**
 * \brief 
 */
void fn_Ztvec_order ( tvec<cufftDoubleComplex> src, tvec<cufftDoubleComplex> rslt, int order )
{
	int blockSize = 256;
    int numBlocks = (src.len + blockSize - 1) / blockSize;
    kernel_Ztvec_order <<<numBlocks, blockSize>>> (src.val, rslt.val, src.len, order);
}

__global__ void kernel_Ztvec_order (	cufftDoubleComplex 	*src,
										cufftDoubleComplex	*rslt,
										int					len,
										int					order )
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if ( idx < len )
	{
		double r = sqrt(src[idx].x*src[idx].x + src[idx].y*src[idx].y);
		double theta = atan2(src[idx].y, src[idx].x);
		double r_n = pow(r,order);
		double theta_n = theta*order;
		rslt[idx].x = r_n * cos(theta_n);
		rslt[idx].y = r_n * sin(theta_n);
	}
}


void fn_Ztvec_setValue ( tvec<cufftDoubleComplex> src, double real, double imag )
{
	int blockSize = 256;
    int numBlocks = (src.len + blockSize - 1) / blockSize;
    kernel_Ztvec_setValue <<<numBlocks, blockSize>>> (src.val, src.len, real, imag);
}

__global__ void kernel_Ztvec_setValue (	cufftDoubleComplex 	*src,
										int					len,
										double				real,
										double				imag )
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if ( idx < len )
	{
		src[idx].x = real;
		src[idx].y = imag;
	}
}


__global__ void kernel_Ztvec_copy ( cufftDoubleComplex 	*rslt, 
									cufftDoubleComplex 	*src,
									int					start_ind,
									int	 				len)
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if ( idx < len )
	{
		rslt[start_ind+idx].x  = src[idx].x;
		rslt[start_ind+idx].y  = src[idx].y;
	}
}


__global__ void kernel_Ztvec_add ( cufftDoubleComplex 	*rslt, 
									cufftDoubleComplex 	*src1, 
									cufftDoubleComplex 	*src2,
									int	 				len,
									double				coeff1,
									double				coeff2 )
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if ( idx < len )
	{
		rslt[idx].x  = coeff1*src1[idx].x + coeff2*src2[idx].x;
		rslt[idx].y  = coeff1*src1[idx].y + coeff2*src2[idx].y;
	}
}


__global__ void kernel_Ztvec_add ( cufftDoubleComplex 	*rslt, 
									cufftDoubleComplex 	*src1, 
									cufftDoubleComplex 	*src2,
									int					start_ind,
									int	 				len,
									double				coeff1,
									double				coeff2 )
{
	int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if ( idx < len )
	{
		rslt[start_ind + idx].x  = coeff1*src1[idx].x + coeff2*src2[start_ind + idx].x;
		rslt[start_ind + idx].y  = coeff1*src1[idx].y + coeff2*src2[start_ind + idx].y;
	}
}


double fn_obt_complex_abs ( cufftDoubleComplex 	*src )
{
	double srcAbs, *srcAbs_g;
	cudaMalloc((void **)&srcAbs_g, 1 * sizeof(double));
	kernel_obt_complex_abs <<<1,1>>> ( src, srcAbs_g );
	checkCudaErrors( cudaMemcpy( &srcAbs, srcAbs_g, 1 * sizeof(double), cudaMemcpyDeviceToHost) );
	checkCudaErrors( cudaFree(srcAbs_g) );
	return srcAbs;
}

__global__ void kernel_obt_complex_abs ( cufftDoubleComplex *src, double *rslt )
{
	int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index == 0)
	{
		rslt[index] = sqrt(src[index].x * src[index].x + src[index].y * src[index].y);
	}
}

__global__ void kernel_complex_divide ( cufftDoubleComplex *F1,
										cufftDoubleComplex *F2, 
										cufftDoubleComplex *rslt )
{
	int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index == 0)
	{
		// (a+ib)/(c+id) = (ac+bd)/(c^2+d^2) + i(bc-ad)/(c^2+d^2);
		double F2norm = F2[index].x*F2[index].x + F2[index].y*F2[index].y;
		rslt[index].x = ( F1[index].x*F2[index].x + F1[index].y*F2[index].y) / F2norm;
		rslt[index].y = ( F1[index].y*F2[index].x - F1[index].x*F2[index].y) / F2norm;
	}
}


/* double: 2D cpu matrix pulled into 1D vector by rows and copied to gpu */
void fn_2DcpuD_to_1DgpuD ( tmat<double> src_2D_h, tvec<double> src_1D_g )
{
	double *src_2D_h_linear = (double*)malloc(sizeof(double)*src_2D_h.row*src_2D_h.col);
	for ( int i = 0; i < src_2D_h.row; i++ )
	{
		for ( int j = 0; j < src_2D_h.col; j++ )
		{
			src_2D_h_linear[i*src_2D_h.col + j] = src_2D_h.val[i][j];
		}
	}
	src_1D_g.row = src_2D_h.row;
	src_1D_g.col = src_2D_h.col;
	checkCudaErrors(cudaMemcpy(src_1D_g.val, src_2D_h_linear, 
							sizeof(double)*src_2D_h.row*src_2D_h.col, cudaMemcpyHostToDevice));
	free(src_2D_h_linear);
}



void fn_tvec_D2Z ( tvec<double> src, tvec<cufftDoubleComplex> rslt )
{
	int blockSize = 256;
    int numBlocks = (src.len + blockSize - 1) / blockSize;
    kernel_tvec_D2Z <<<numBlocks, blockSize>>> ( src.val, rslt.val, src.len );
}

__global__ void kernel_tvec_D2Z (	double *src,
									cufftDoubleComplex *rslt,
									int					len )
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if ( idx < len )
	{
		rslt[idx].x = src[idx];
		rslt[idx].y = 0.0;
	}
}


/**
 * \brief	Save '<double>tvec' vector;
 */
void fn_Dtvec_save ( tvec<double> src_g, const char *saveStr )
{
	char fwFile[FILELEN];
	/* save tvec; */
	sprintf(fwFile, "%s/%s", rsltDir, saveStr);
	checkCudaErrors( cudaDeviceSynchronize() );
	tvec<double> src_h = fn_tvec_init_c<double> ( src_g.len );
	checkCudaErrors(cudaMemcpy(src_h.val, src_g.val, src_g.len*sizeof(double), cudaMemcpyDeviceToHost));
	/* open file; */
	FILE *fwPath = fopen(fwFile, "w");
	if ( fwPath == NULL )
		printf("%s error.\n", fwFile);

	/* save data; */
	fprintf(fwPath, "%d\t%d\t%d\n", src_g.row, src_g.col, src_g.len);
	for ( int i = 0; i < src_h.len; i++ )
		fprintf(fwPath, "%+.15E\n", src_h.val[i]);
	fclose(fwPath);

	fn_tvec_free_c <double> 	( src_h );
}




/**
 * \brief	Save '<cufftDoubleComplex>tvec' vector;
 */
void fn_Ztvec_save ( tvec<cufftDoubleComplex> src_g, const char *saveStr )
{
	char fwFile[FILELEN];
	/* save tvec; */
	sprintf(fwFile, "%s/%s", rsltDir, saveStr);
	checkCudaErrors( cudaDeviceSynchronize() );
	tvec<cufftDoubleComplex> src_h = fn_tvec_init_c<cufftDoubleComplex> ( src_g.len );
	checkCudaErrors(cudaMemcpy(src_h.val, src_g.val, src_g.len*sizeof(cufftDoubleComplex), cudaMemcpyDeviceToHost));
	/* open file; */
	FILE *fwPath = fopen(fwFile, "w");
	if ( fwPath == NULL )
		printf("%s error.\n", fwFile);

	/* save data; */
	fprintf(fwPath, "%d\t%d\t%d\n", src_g.row, src_g.col, src_g.len);
	for ( int i = 0; i < src_h.len; i++ )
		fprintf(fwPath, "%+.15E\t\t%+.15E\n", src_h.val[i].x, src_h.val[i].y);
	fclose(fwPath);

	fn_tvec_free_c <cufftDoubleComplex> 	( src_h );
}


void fn_Dtmat_save ( tvec<double> src_g, const char *saveStr )
{
	char fwFile[FILELEN];
	/* save tvec; */
	sprintf(fwFile, "%s/%s", rsltDir, saveStr);
	checkCudaErrors( cudaDeviceSynchronize() );
	tvec<double> src_h = fn_tvec_init_c<double> ( src_g.len );
	checkCudaErrors(cudaMemcpy(src_h.val, src_g.val, src_g.len*sizeof(double), cudaMemcpyDeviceToHost));
	/* open file; */
	FILE *fwPath = fopen(fwFile, "w");
	if ( fwPath == NULL )
		printf("%s error.\n", fwFile);

	/* save data; */
	fprintf(fwPath, "%d\t%d\t%d\n", src_g.row, src_g.col, src_g.len);
	for ( int i = 0; i < src_g.row; i++ )
	{
		for ( int j = 0; j < src_g.col; j++ )
			fprintf(fwPath, "%+.15E\t", src_h.val[i*src_g.col+j]);
		fprintf(fwPath, "\n");
	}
	fclose(fwPath);

	fn_tvec_free_c <double> 	( src_h );
}


/**
*
*
 */
void fn_DtCSRmat_save ( tCSRmat<double> src, const char *saveStr )
{
	
	char fwFile[FILELEN];
	/* save tvec; */
	sprintf(fwFile, "%s/%s", rsltDir, saveStr);
	/* open file; */
	FILE *fwPath = fopen(fwFile, "w");
	if ( fwPath == NULL )
		printf("%s error.\n", fwFile);

	/* save IA and JA */
	fprintf(fwPath, "%d\t%d\t%d\n", src.row, src.col, src.nnz);
	int *IA = (int*)malloc(sizeof(int)*(src.row+1));
	int *JA = (int*)malloc(sizeof(int)*(src.nnz));
	double *val = (double*)malloc(sizeof(double)*(src.nnz));

	checkCudaErrors( cudaDeviceSynchronize() );
	checkCudaErrors(cudaMemcpy(IA, src.IA, 
							sizeof(int)*(src.row+1), cudaMemcpyDeviceToHost));
	checkCudaErrors(cudaMemcpy(JA, src.JA, 
							sizeof(int)*(src.nnz), cudaMemcpyDeviceToHost));
	checkCudaErrors(cudaMemcpy(val, src.val, 
							sizeof(double)*(src.nnz), cudaMemcpyDeviceToHost));

	for ( int i = 0; i <= src.row; i++ )
		fprintf(fwPath, "%d\n", IA[i]);
	for ( int i = 0; i < src.nnz; i++ )
		fprintf(fwPath, "%d\n", JA[i]);
	for ( int i = 0; i < src.nnz; i++ )
		fprintf(fwPath, "%+.15E\n", val[i] );
	fclose(fwPath);

	free(IA);
	free(JA);
	free(val);
}





/**
 * \brief	Read double tvec;
 *
 */
tvec<double> fn_tvec_read_double ( char filename[] )
{
	int row;	// number of rows;
	int col;	// number of columns;
	int len;	// number of element; equal to row * col;
	tvec<double> rslt_g;
	tvec<double> rslt_h;

	int     val;
    FILE    *fp;

    fp = fopen(filename, "r");
    if ( fp == NULL )	// invalid file;
	{
		printf("Error using 'fn_tmat_read'.\n");
		printf("Unable to read file '%s'. No such file or directory.\n", filename);
	}

	val = fscanf(fp, "%d", &(row));		// read 'row';
	val = fscanf(fp, "%d", &(col));		// read 'col';
	val = fscanf(fp, "%d", &(len));		// read 'ele';

	/* read 'rslt'; */
	rslt_h = fn_tvec_init_c<double> ( len );
	rslt_g = fn_tvec_init_g<double> ( len );
	for ( int i = 0; i < len; i++ )
	{
		val = fscanf(fp, "%lf", &(rslt_h.val[i]));
	}
    fclose(fp);
	rslt_g.row = row;
	rslt_g.col = col;

	checkCudaErrors( cudaMemcpy(rslt_g.val, rslt_h.val, len*sizeof(double), cudaMemcpyHostToDevice) );
	fn_tvec_free_c <double> ( rslt_h );

	return rslt_g;
}



/**
 * \brief	Read complex tvec;
 *
 */
tvec<cufftDoubleComplex> fn_tvec_read_complex ( char filename[] )
{
	int row;	// number of rows; default value is 1;
	int col;	// number of cols; default value is 1;
    int len;	// number of elements;
	tvec<cufftDoubleComplex> rslt_h;
	tvec<cufftDoubleComplex> rslt_g;

    int     val;
    FILE    *fp;

    fp = fopen(filename, "r");
    if ( fp == NULL )	// invalid file;
	{
		printf("Error using 'fn_tmat_read'.\n");
		printf("Unable to read file '%s'. No such file or directory.\n", filename);
	}

	val = fscanf(fp, "%d", &(row));		// read 'row';
	val = fscanf(fp, "%d", &(col));		// read 'col';
	val = fscanf(fp, "%d", &(len));		// read 'len';

	/* read 'rslt'; */
	rslt_h = fn_tvec_init_c <cufftDoubleComplex> ( len );
	rslt_g = fn_tvec_init_g <cufftDoubleComplex> ( len );
	for ( int i = 0; i < len; i++ )
	{
		val = fscanf(fp, "%lf", &(rslt_h.val[i].x));
		val = fscanf(fp, "%lf", &(rslt_h.val[i].y));
	}
    fclose(fp);
	rslt_g.row = row;
	rslt_g.col = col;

	checkCudaErrors( cudaMemcpy(rslt_g.val, rslt_h.val, len*sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice) );
	fn_tvec_free_c <cufftDoubleComplex> ( rslt_h );

	return rslt_g;
}

/* rslt = alpha * src + beta * rslt */
__global__ void kernel_CSRmat_add ( int *src_IA, 	int *src_JA, 	double *src_val,
									int *rslt_IA, 	int *rslt_JA, 	double *rslt_val,
									double alpha, double beta, int num_rows )
{
	int row = blockIdx.x*blockDim.x + threadIdx.x;
	if (row < num_rows)
	{
		int row_start_src = src_IA[row];
		int row_end_src   = src_IA[row+1];
		int row_start_rslt = rslt_IA[row];
		int row_end_rslt   = rslt_IA[row+1];

		for (int i=row_start_rslt; i<row_end_rslt; i++)
		{
			for (int j=row_start_src; j<row_end_src; j++)
			{
				if ( src_JA[j] == rslt_JA[i])
				{
					rslt_val[i] = alpha*src_val[j] + beta*rslt_val[i];
					break;
				}
			}
		}
	}

}


void fn_tvec_Z2D ( tvec<cufftDoubleComplex> src, tvec<double> rslt  )
{
	int blockSize = 256;
    int numBlocks = (src.len + blockSize - 1) / blockSize;
    kernel_tvec_Z2D <<<numBlocks, blockSize>>> ( src.val, rslt.val, src.len );
}

__global__ void kernel_tvec_Z2D (	cufftDoubleComplex 	*src,
									double 				*rslt,
									int					len )
{
	int idx = blockIdx.x*blockDim.x + threadIdx.x;
	if ( idx < len )
	{
		rslt[idx] = src[idx].x;
	}
}
