#ifndef __Data_h
#define __Data_h

#include "Head.h"

#define DATALEN 32
#define STRLEN	64
#define WORDLEN 128
#define FILELEN0 256
#define FILELEN 512
#define ZEROTOL 1e-10

extern char main_type[STRLEN];		// the type of the main code;
extern char model_type[STRLEN];		// the type of the Landau model; LB/LP;
extern const char *para_flag;		// the flag of parameters;
extern char paraDir[FILELEN0];		// the directory about parameters;
extern char rsltDir[FILELEN0];		// the directory to save results;



/**
 * \struct	stu_sort;
 * \brief	define the structure body to return indexes after sorting;
 */
typedef struct stu_sort
{
	int		ind;
	double	val;
} stu_sort;


/* --------------------		Sparse matrix	--------------------*/

/**
 * \brief	Sparse matrix of <typename T> type in CSR format;
 *
 * CSR Format (IA,JA,val) in <typename T>;
 *
 * <typename T>:	int, float, double;
 *
 * \note	The starting index of IA is 0;
 */
template <typename T>
struct tCSRmat
{
    int row;	// row number of matrix A;
    int col;	// column of matrix A;
    int nnz;	// number of nonzero entries;
    int *IA;	// integer array of row pointers, the size is row+1;
    int *JA;	// integer array of column indexes, the size is nnz;
     T	*val;	// nonzero entries of A;
};

/* --------------------		Sparse matrix	--------------------*/

/* --------------------		Dense matrix	--------------------*/

/**
 * \brief	Vector with 'len' entries of <typename T> type;
 *
 * <typename T>:	int, float, double;
 *
 * \note!	row = 1, col = 1;	for a vector;
 *
 */
template <typename T>
struct tvec
{
	int row;	// number of rows; default value is 1;
	int col;	// number of cols; default value is 1;
    int len;	// number of elements;
     T	*val;	// actual vector entries;
};


/**
 * \brief	Matrix with 'row x col' entries of <typename T> type;
 *
 * <typename T>:	int, float, double;
 *
 */
template <typename T>
struct tmat
{
    int row;	// number of rows;
	int col;	// number of columns;
	int ele;	// number of element; equal to row * col;
	 T	**val;	// actual matrix entries;
};

/* --------------------		Dense matrix	--------------------*/

/* --------------------		FFTW, GJP, bnd	--------------------*/

/**
 * \brief	Some variables for convenient FFTW;
 *
 */
typedef struct stu_cufft_var
{
	tvec<double>	indKspace;			// k in Fourier space;	row = cplxDofs, col = dimCpt;
	tvec<double> 	projPlane;			// R'PBk;				row = cplxDofs, col = dimPhy;
	tvec<double> 	Gsquare;			// |R'PBk|^2;			len = cplxDofs;

	tvec<cufftDoubleComplex> rhoCplx;		// rho in reciprocal space;					len = cplxDofs;
	tvec<cufftDoubleComplex> gradient;	// gradient part of the considering model;	len = cplxDofs;
	tvec<cufftDoubleComplex> fftw_Ctmp;	// temporal variables for FFTW;				len = cplxDofs;
	tvec<cufftDoubleComplex> fftw_Rtmp;	// temporal variables for FFTW;				len = cplxDofs;
	tvec<cufftDoubleComplex> quadTerm;	// quadratic term in reciprocal space;		len = cplxDofs;
	tvec<cufftDoubleComplex> cubTerm;		// cubic term in reciprocal space;			len = cplxDofs;
	tvec<cufftDoubleComplex> quarTerm;	// quartic term in reciprocal space;		len = cplxDofs;

	cufftHandle 		cufftPlan;
	cufftHandle 		cufftPlan2;
	cublasHandle_t 		cuBlasHandle;
} stu_cufft_var;



/**
 * \struct stu_GJP_var;
 * \brief  Some variables for convenient General Jacobi Polynomials;
 *
 */
typedef struct stu_GJP_var
{
	int				polyDegree;		// the degree of general Jacobi polynomials;

	double			alpha, beta;	// J^{alpha, beta}; see Jacobi polynomials;
	int				nd;				// the degree of the Legendre polynomial;
	int				xlen;			// the length of x, w;
	double			x_range;		// the distance between the two anchoring planes; (* 2);
	tvec<double>	x;				// the Legendre-Gauss-Lobatto (LGL) nodes;	len = xlen;
	tvec<double>	w;				// the corresponding weights;				len = xlen;

	tvec<double>	d0JJ;			// general Jacobi polynomial (GJP);		row = xlen; col = nd;
	tvec<double>	d1JJ;			// the first-order derivative of GJP;	row = xlen; col = nd;
	tvec<double>	d2JJ;			// the second-order derivative of GJP;	row = xlen; col = nd;	
	tvec<double>	d3JJ;			// the third-order derivative of GJP;	row = xlen; col = nd;
	tvec<double>	d4JJ;			// the fourth-order derivative of GJP;	row = xlen; col = nd;	

	tvec<cufftDoubleComplex> w_Z;
	tvec<cufftDoubleComplex> d0JJ_Z;
	tvec<cufftDoubleComplex> d2JJ_Z;
	tvec<cufftDoubleComplex> d4JJ_Z;
	tvec<cufftDoubleComplex> d0JJw_Z;

	tCSRmat<double> innSMatd0JJ;	// (d0JJ, d0JJ)_{w};		row = col = nd;
	tCSRmat<double> innSMatd1JJ;	// (d1JJ, d1JJ)_{w};		row = col = nd;
	tCSRmat<double> innSMatd2JJ;	// (d2JJ, d2JJ)_{w};		row = col = nd;
	tCSRmat<double> innSMatd3JJ;	// (d3JJ, d3JJ)_{w};		row = col = nd;
	tCSRmat<double> innSMatd4JJ;	// (d4JJ, d4JJ)_{w};		row = col = nd;

	cublasHandle_t 	 cuBlasHandle;
	cusparseHandle_t cuSparseHandle;

} stu_GJP_var;


/**
 * \brief	The introducted polynomials to make boundaries homogeous;
 */
typedef struct stu_bnd_var
{
	int		polyDegree;		// the degree of general Jacobi polynomials;

	int 	nd;				// the degree of the Legendre polynomial;
	int		xlen;			// the length of x;
	int		cplxDofs;		// the number of discrete points in computational space;
	double	x_range;		// the distance between the two anchoring planes; (* 2);

	/* project rhoCplx on the x space; */
	tvec<cufftDoubleComplex> rhoJCplx;
	tvec<cufftDoubleComplex> rhoJCplxOld;	// only for bdf

	/**
	 * the polynomials for deal with inhomogeneous boundary conditions;
	 *	LB: d0bnd, d1bnd, d2bnd;		total 3;
	 *	LP: d0bnd, d1bnd, ..., d6bnd;	total 7;
	 */
	tvec<cufftDoubleComplex> d0bnd;
	tvec<cufftDoubleComplex> d1bnd;
	tvec<cufftDoubleComplex> d2bnd;
	tvec<cufftDoubleComplex> d3bnd;
	tvec<cufftDoubleComplex> d4bnd;
	tvec<cufftDoubleComplex> d5bnd;
	tvec<cufftDoubleComplex> d6bnd;

	cublasHandle_t 		cuBlasHandle;
	cusolverSpHandle_t 	cuSolverHandle;

} stu_bnd_var;

/* --------------------		bulk and system		--------------------*/

/**
 * \struct stu_bulk_param;
 * \brief  Input the parameters of the bulk phase;
 *
 * Input the parameters of the bulk phase, reading from disk file;
 */
typedef struct stu_bulk_param
{
	char	phase[STRLEN];		// the type of the bulk phase;
	bool	isSave;				// true: save; false: not save;
	int		sflag;				// 1: left; 2: right;
	int		print_level;		// the printing level; 0 is not displayed;

	/* the rotation order and rotation angles around x,y,z-axis; */
	char motion_order[STRLEN];	// the motion order including rotate_transl, transl_rotate;
	char rotate_order[STRLEN];	// the rotation order; work for 3D; such as xyz;
	tvec<double> rotate_angle_c;// counterclockwise rotation angle; rotation order and axis are determined by rotate_order;
	/* the translation vector; */
	tvec<double> transl_var_c;	// translation vector; denote t; translation along x,y,z-direction;
	tvec<double> translVec;	

	/* the calculation and plotting parameters; */
	int		Four_num;			// the number of Fourier discrete points along each direction;
	double	enlarge;			// enlarge the plotting range;
	int		plot_num;			// the number of plotting points along each direction;

	/* parameters depending on the bulk phase; */
	int		dimPhy;				// dimensionality of physical space;
	int		dimCpt;				// dimensionality of computational space;
	int		nfold;				// only for the projection matrix of quasicrystals;
	/* initial reciprocal box; */
	char	boxType[STRLEN];	// the type of computational box including 'cube', 'cuboid', 'hex';
	tmat<double> rcpBox_c;		// computational box in reciprocal space;
	tvec<double> rcpBox;
	/* initial values; */
	int		initNum;			// the number of initial spectral points;
	tmat<int> initIndex_c;		// the indexes of initial values;
	tvec<int> initIndex;
	tvec<cufftDoubleComplex> initCoeff_c; // the Fourier coefficients of initial values;
	tvec<cufftDoubleComplex> initCoeff;

	/* spatial grids; */
	tvec<int> NCpt;			// space grid;
	int		cplxDofs;			// the number of discrete points in computational space;

	/* computational box, projection matrix, rotational matrix, and translation vector; */
	tvec<double> dirBox;

	tvec<double> projMat;			// projection matrix; denote P;
	tvec<double> rotateMat;		// rotational matrix; denote R;
	tvec<double> rotateProjBoxMat;	// R'PB;
	tvec<double> translProjBoxVec;	// t'PB;

	/* model parameters are given by stu_system_param; */
	int		scale_num;			// the number of length scales;
	tvec<double> scale_val;
	double	model_xi;			// the penalty factor;
	double	model_tau;			// the coefficient before quadratic term;
	double	model_gamma;		// the coefficient before cubic term;
	double	model_kappa;		// the coefficient before quartic term;

	/* iteration parameters; */
	double	tol;				// the maximal tolerance error;
	double	step_size;			// the time steeping size;
	int		iter_max;			// the maximal iterator;
	int		print_step;			// the stepping size for printing data;
	int		save_step;			// the stepping size for saving data;
	char save_type[STRLEN];		// the type of saving data; 
								// followed by Fourier coefficient, density, plane wave; 
								// y: yes; n: no;
	
	/* parameters to optimize computational box; */
	double	opt_tol;			// the maximal tolerance energy error of optimization;
	int		opt_iter_max;		// the maximal iterator of optimization;
	int		opt_save_step;		// the stepping size for saving data in optimization;
	int		box_bbType;			// the type of BB stepping size in box optimization;
	int		box_iter_max;		// the maximal iterator in box optimization;
	double	box_step_size;		// the initial stepping size in box optimization;
	double	box_tol;			// the maximal tolerance error in box optimization;


	/* structure body 'stu_fftw_var' for calculating stable bulk phase; */
	stu_cufft_var sfftvType;
	stu_cufft_var *sfftv = &sfftvType;

	/* structure body 'stu_bnd_var' to make boundaries homogeneous; */
	stu_bnd_var sbndvType;		// in the original space;
	stu_bnd_var *sbndv = &sbndvType;

	/* structure body 'stu_bnd_var' to make boundaries homogeneous; */
	stu_bnd_var srebndvType;		// in the original space;
	stu_bnd_var *srebndv = &srebndvType;

	cublasHandle_t 		cuBlasHandle;
} stu_bulk_param;


/**
 * \struct stu_system_param;
 * \brief  Input the interface parameters;
 *
 * Input interface parameters, reading from disk file;
 */
typedef struct stu_system_param
{
	char iter_method[STRLEN];	// iteration method;
	int		print_level;		// the printing level; 0 is not displayed;
	bool	isSave;				// true: save; false: not save;
	/* model parameters; */
	int		scale_num;			// the number of length scales;
	double	scale_val_c[DATALEN];	// the values of length scale;
	tvec<double> scale_val;
	double	model_xi;			// the penalty factor;
	double	model_tau;			// the coefficient before quadratic term;
	double	model_gamma;		// the coefficient before cubic term;
	double	model_kappa;		// the coefficient before quartic term;

	/* spatial discrete parameters; */
	int		GJP_degree;			// the degree of General Jacobi Polynomial up to GJP_degree; (Nx)
	int		LGL_num;			// the number of Legendre Gauss-Lobatto points; i.e. discrete x; (Mx)
	int		Four_num;			// the number of Fourier discrete points along each direction;

	char x_range_type[STRLEN];	// the calculation type of x_range;
	double	x_range;			// the distance between the two anchoring planes; (* 2);

	double	smooth;				// the smooth constant to connect the two bulk phases;
	double	initDist1;			// the end position of the left bulk phase when we construct initial value;
	double	initDist2;			// the end position of the rigth bulk phase when we construct initial value;

	/* iteration parameters; */
	double	tol;				// the maximal tolerance error;
	double	tolham;				// the maximal tolerance error of Hamilton;
	double	step_size;			// the time stepping size;
	double	step_min;			// the lower bound of time steeping size;
	double	step_max;			// the upper bound of time steeping size;
	int		iter_load;			// the loading iterator;
	int		iter_max;			// the maximal iterator;
	int		print_step;			// the stepping size for printing data;
	int		save_step;			// the stepping size for saving data;
	char save_type[STRLEN];		// the type of saving data; 
								// followed by Fourier coefficient, density, plane wave; 
								// y: yes; n: no;

	/* some iteration parameters for PCG_BDF method; */
	double	bdf_tol;			// the maximal tolerance error to end the first-order method;
	double	bdf_step_size;		// the step size of the BDF2 method

	/* plotting parameters; */
	double	y_start;			// the range start position in the y-direction;
	double	z_start;			// the range start position in the z-direction;
	double	y_range;			// the plot range along y-direction;
	double	z_range;			// the plot range along z-direction;
	int		y_num;				// the number of discrete points along y-direction;
	int		z_num;				// the number of discrete points along z-direction;

	/* common 'rotateProjBoxMat'; */
	int		searchReg;			// the searching range in the computation of common 'rotateProjBoxMat';
	int		dimRePhy;			// the number of row of 'rotateProjBoxMat';
	int		dimReCpt;			// the number of column of 'rotateProjBoxMat';
	tvec<int> NCpt;				// space grid of the Fourier direction;
	int		cplxReDofs;			// i.e. pow(Four_num, dimReCplx);
	char com_projmat_way[STRLEN];	// the way to get the common 'rotateProjBoxMat';
	tmat<double> rotateProjBoxMat_c;
	tvec<double> rotateProjBoxMat;	// the common 'rotateProjBoxMat';

	/* iteration variables; */
	tCSRmat<double>	   interact_grad;		// the interaction potential operator;
	tCSRmat<double>	   iter_matrix;			// the sparse matrix for iteration;
	tvec<cufftDoubleComplex> interact_bnd_grad;	// the interaction potential operator on boundaries;
	tvec<cufftDoubleComplex> iter_rho_rhs;		// the right term for iteration; u^{n}/step_size;
	tvec<cufftDoubleComplex> iter_entropy_rhs;	// the right term for iteration; f(phi) + xi^2(\Delta+1)^2 p;
	tvec<cufftDoubleComplex> grad_err;			// the gradient error;

	/* structure body 'stu_fftw_var' for calculating the interface system; */
	stu_cufft_var sfftvType;
	stu_cufft_var *sfftv = &sfftvType;

	/* structure body 'stu_GJP_var' for projecting bulk phase; */
	stu_GJP_var sGJPvType;
	stu_GJP_var *sGJPv = &sGJPvType;

	/* structure body 'stu_bnd_var' for calculating the interface system; */
	stu_bnd_var scbndvType;		// under the common 'rotateProjBoxMat';
	stu_bnd_var *scbndv = &scbndvType;

	/* massVec; */
	tvec<cufftDoubleComplex> massVec;				// for mass conservation;

	cublasHandle_t 		cuBlasHandle;
	cusparseHandle_t 	cuSparseHandle;
	cusolverSpHandle_t 	cuSolverHandle;

} stu_system_param;

/* --------------------		bulk and system		--------------------*/

#endif
