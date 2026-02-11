/*! \file	AuxInput.cu
 *
 *  \brief	Read input parameters
 *
 */

#include "Head.h"
#include "Data.h"
#include "Mytimer.h"
#include "DataOperators.h"
#include "Functs.h"

/*---------------------------------*/
/*--      Public Functions       --*/
/*---------------------------------*/


/**
 * \brief	Read 'main_type' from the parameter file;
 */
void fn_obt_main_type (  )
{
	/* parameter file; */
	char paraFile[FILELEN];
	sprintf(paraFile, "./para/%s/input%s.dat", paraDir, para_flag);
	printf("parameter file: %s.\n\n", paraFile);

    char    buffer[STRLEN]; // Note: max number of char for each line!
    int     val;
	int		status = 1;		// 1: success; 0: failure;
    FILE    *fp;

    fp = fopen(paraFile, "r");
    if ( fp == NULL )	// invalid file;
	{
		printf("Error using 'fn_obt_main_type'.\n");
		printf("Unable to read file '%s'. No such file or directory.\n", paraFile);
	}

    while ( status == 1 )
	{
        char    sbuff[STRLEN];
    
        val = fscanf(fp, "%s", buffer);
        if (val==EOF) break;
        if (val!=1) { status = 0; break; }
        if (buffer[0]=='#' || buffer[0]=='%' || buffer[0]=='|' || buffer[0]=='/')
		{
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
            continue;
        }
    
        /* match keyword and scan for value; */
		if ( strcmp(buffer, "main_type") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%s", sbuff);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			strcpy(main_type, sbuff);
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
	}
    fclose(fp);
	printf("\t The type of main code is %s.\n\n", main_type);

#if DEBUG_MODE > 1
    printf("### DEBUG: Reading input (interface) status = %d\n", status);
#endif
}



/**
 * \brief	The main code of input parameters;
 *
 * \param	sbulkparam1		Input parameters about the left bulk phase;
 * \param	sbulkparam2		Input parameters about the right bulk phase;
 * \param	ssysparam		Input parameters about the interface system;
 *
 */
void fn_param_input (	stu_bulk_param			*sbulkparam1,
						stu_bulk_param			*sbulkparam2,
						stu_system_param		*ssysparam )
{
	printf(" <========== Input parameters ==========> \n\n");
	checkCudaErrors( cudaDeviceSynchronize() );
	mytimer_t timer;
	timer.reset();
	timer.start();

	char paraFile[FILELEN];
	sprintf(paraFile, "./para/%s/input%s.dat", paraDir, para_flag);

	/* parameters about the left/right bulk phase; */
	sbulkparam1->sflag = 1;
	sbulkparam2->sflag = 2;
	fn_stu_bulk_param_input( paraFile, sbulkparam1 );
	fn_stu_bulk_param_input( paraFile, sbulkparam2 );

	/* parameters about the interface system; */
	fn_stu_system_param_input( paraFile, ssysparam );

	/**
	 * the parameters about GJPs;
	 * correct for LB, LP,...
	 */
	ssysparam->sGJPv->polyDegree = 4 * ssysparam->scale_num;
	ssysparam->sGJPv->alpha		 = 2.0 * ssysparam->scale_num;
	ssysparam->sGJPv->beta		 = 2.0 * ssysparam->scale_num;
	ssysparam->sGJPv->nd		 = ssysparam->GJP_degree + 1;
	ssysparam->sGJPv->xlen		 = ssysparam->LGL_num	+ 1;

	/* directory for saving results; */
	sprintf(rsltDir, "./result/%s_%s_%s_%s", model_type,
			sbulkparam1->phase, sbulkparam2->phase, para_flag);

	/* adjust model parameters; */
	fn_adjust_system_model_param ( ssysparam );

	/* copy parameter from stu_system_param to stu_bulk_param; */
	fn_param_copy_system_to_bulk( ssysparam, sbulkparam1 );
	fn_param_copy_system_to_bulk( ssysparam, sbulkparam2 );

	/* save parameters;
	 *	if the computational box will be optimized, so we save it again;
	 */
	mkdir("./result/", 0755);
	mkdir(rsltDir, 0755);		// create fold;
	fn_param_save ( sbulkparam1, sbulkparam2, ssysparam, "init" );

	/* print parameters; */
	fn_stu_bulk_param_print( sbulkparam1 );
	fn_stu_bulk_param_print( sbulkparam2 );
	if ( strcmp( main_type, "stable_system" ) == 0 )
		fn_stu_system_param_print( ssysparam );

	checkCudaErrors( cudaDeviceSynchronize() );
	timer.pause();
	printf("\n\t ***** time cost of loading parameters: %f seconds *****\n\n", 
			timer.get_current_time());
}




/**
 * \brief	Read input parameters from disk file;
 *
 * \param	fname			File name for input file;
 * \param	sbulkparam		Input parameters about bulk phases;
 *
 */
void fn_stu_bulk_param_input (	const char		*fname,
								stu_bulk_param	*sbulkparam )
{
	int		sflag = sbulkparam->sflag;
    char    buffer[STRLEN]; // Note: max number of char for each line!
    int     val;
	int		status = 1;		// 1: success; 0: failure;
    FILE    *fp;

	/* memory allocation of 'rotate_angle' and 'transl_var'; */
	sbulkparam->rotate_angle_c 	= fn_tvec_init_c<double> ( 3 );
	sbulkparam->transl_var_c	= fn_tvec_init_c<double> ( 3 ); 

    fp = fopen(fname,"r");
    if ( fp == NULL )	// invalid file;
	{
		printf("Error using 'fn_stu_bulk_param_input'\n");
		printf("Unable to read file '%s'. No such file or directory.\n", fname);
		return;			// return the default values;
	}
    
    while ( status == 1 )
	{
        int     ibuff;
        double  dbuff;
        char    sbuff[STRLEN];
		char	keyword[WORDLEN];
    
        val = fscanf(fp, "%s", buffer);
        if (val==EOF) break;
        if (val!=1) { status = 0; break; }
        if (buffer[0]=='#' || buffer[0]=='%' || buffer[0]=='|' || buffer[0]=='/')
		{
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
            continue;
        }
    
        /* match keyword and scan for value; */
		sprintf(keyword, "bulk%d_phase", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%s", sbuff);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			strcpy(sbulkparam->phase, sbuff);
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_print_level", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->print_level = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		/* motion order: rotate, then translate; translate, then rotate; */
		sprintf(keyword, "bulk%d_motion_order", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%s", sbuff);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			strcpy(sbulkparam->motion_order, sbuff);
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		/* the rotation order and rotation angles around x,y,z-axis; */
		sprintf(keyword, "bulk%d_rotate_order", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%s", sbuff);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			strcpy(sbulkparam->rotate_order, sbuff);
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_rotate_angle", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			for ( int i = 0; i < sbulkparam->rotate_angle_c.len; i++ )
			{
				val = fscanf(fp, "%lf", &(dbuff));
				if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
				sbulkparam->rotate_angle_c.val[i] = dbuff;
			}
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		/* the translation vector; */
		sprintf(keyword, "bulk%d_transl_var", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			for ( int i = 0; i < sbulkparam->transl_var_c.len; i++ )
			{
				val = fscanf(fp, "%lf", &(dbuff));
				if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
				sbulkparam->transl_var_c.val[i] = dbuff;
			}
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		/* the calculation and plotting parameters; */
		sprintf(keyword, "bulk%d_Four_num", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->Four_num = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_enlarge", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->enlarge = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_plot_num", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->plot_num = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_tol", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->tol = dbuff;				// load coefficient;
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->tol *= pow(10, dbuff);		// load index;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_step_size", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->step_size = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_iter_max", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->iter_max = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_print_step", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->print_step = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_save_step", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->save_step = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_save_type", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%s", sbuff);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			strcpy(sbulkparam->save_type, sbuff);
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		/* parameters to optimize computational box; */
		sprintf(keyword, "bulk%d_opt_tol", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->opt_tol = dbuff;				// load coefficient;
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->opt_tol *= pow(10, dbuff);		// load index;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_opt_iter_max", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->opt_iter_max = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_opt_save_step", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->opt_save_step = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_box_bbType", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->box_bbType = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_box_iter_max", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->box_iter_max = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_box_step_size", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->box_step_size = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		sprintf(keyword, "bulk%d_box_tol", sflag);
		if ( strcmp(buffer, keyword) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->box_tol = dbuff;				// load coefficient;
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->box_tol *= pow(10, dbuff);		// load index;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
    }
    fclose(fp);

	/* read the natural parameters of bulk phases; */
	fn_bulk_nature_param_input (sbulkparam);

	/* discrete grids; */
	sbulkparam->NCpt = fn_tvec_init_g<int> ( sbulkparam->dimCpt );
	fn_Itvec_setValue (sbulkparam->NCpt, sbulkparam->Four_num);
	sbulkparam->cplxDofs = int(pow(sbulkparam->Four_num, sbulkparam->dimCpt));
	
	/* direction box in real space; */
	sbulkparam->dirBox = fn_tvec_init_g <double> ( sbulkparam->dimCpt * sbulkparam->dimCpt );
	sbulkparam->dirBox.row = sbulkparam->dimCpt;	sbulkparam->dirBox.col = sbulkparam->dimCpt;	
	obtDualBox( sbulkparam->rcpBox, sbulkparam->dirBox );

	sbulkparam->rotateProjBoxMat = fn_tvec_init_g <double> ( sbulkparam->dimPhy * sbulkparam->dimCpt );
	sbulkparam->rotateProjBoxMat.row = sbulkparam->dimPhy;	sbulkparam->rotateProjBoxMat.col = sbulkparam->dimCpt;

	sbulkparam->translProjBoxVec = fn_tvec_init_g <double> ( sbulkparam->dimCpt );
	sbulkparam->translProjBoxVec.row = sbulkparam->dimCpt;	sbulkparam->translProjBoxVec.col = 1;

	/* initialization; */
	checkCudaErrors( cublasCreate_v2(&sbulkparam->cuBlasHandle) );

	/* projection matrix; */
	fn_obt_projection_matrix ( sbulkparam );

	/* rotation matrix; */
	fn_obt_rotation_matrix ( fname, sbulkparam );

	/* translation vec; */
	fn_obt_translation_vector ( sbulkparam );

	/* calculate rotateMat' * projMat * rcpBox; */
	fn_obt_rotateProjBox_matrix ( sbulkparam );

	/* calculate translVec' * projMat * rcpBox; */
	fn_obt_translProjBox_vec ( sbulkparam );

#if DEBUG_MODE > 1
    printf("### DEBUG: Reading input (bulk %d) status = %d\n", sflag, status);
#endif
}



/**
 * \brief	Read input parameters from disk file;
 *
 * \param	fname			File name for input file;
 * \param	ssysparam		Input parameters about the interface;
 *
 */
void fn_stu_system_param_input (	const char		*fname,
								stu_system_param	*ssysparam)
{
    char    buffer[STRLEN]; // Note: max number of char for each line!
    int     val;
	int		status = 1;		// 1: success; 0: failure;
    FILE    *fp;
   
    fp = fopen(fname,"r");
    if ( fp == NULL )	// invalid file;
	{
		printf("Error using 'fn_stu_system_param_input'\n");
		printf("Unable to read file '%s'. No such file or directory.\n", fname);
		return;			// return the default values;
	}
    
    while ( status == 1 )
	{
        int     ibuff;
        double  dbuff;
        char    sbuff[STRLEN];
		char	keyword[WORDLEN];
    
        val = fscanf(fp, "%s", buffer);
        if (val==EOF) break;
        if (val!=1) { status = 0; break; }
        if (buffer[0]=='#' || buffer[0]=='%' || buffer[0]=='|' || buffer[0]=='/')
		{
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
            continue;
        }
    
        /* match keyword and scan for value; */
		if ( strcmp(buffer, "model_type") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%s", sbuff);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			strcpy(model_type, sbuff);
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "com_projmat_way") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%s", sbuff);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			strcpy(ssysparam->com_projmat_way, sbuff);
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "iter_method") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%s", sbuff);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			strcpy(ssysparam->iter_method, sbuff);
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "print_level") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->print_level = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		/* model parameters; */
		else if ( strcmp(buffer, "scale_num") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->scale_num = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "scale_val") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			for ( int i = 0; i < ssysparam->scale_num; i++ )
			{
				val = fscanf(fp, "%lf", &(dbuff));
				if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
				ssysparam->scale_val_c[i] = dbuff;
			}
			ssysparam->scale_val = fn_tvec_init_g <double> (ssysparam->scale_num);
			checkCudaErrors( cudaMemcpy(ssysparam->scale_val.val, ssysparam->scale_val_c, ssysparam->scale_num*sizeof(double), cudaMemcpyHostToDevice) );
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "model_xi") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->model_xi = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "model_tau") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->model_tau = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "model_gamma") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->model_gamma = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "model_kappa") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->model_kappa = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		/* spatial discrete parameters; */
		else if ( strcmp(buffer, "GJP_degree") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->GJP_degree = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "LGL_num") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->LGL_num = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "Four_num") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->Four_num = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "x_range_type") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%s", sbuff);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			strcpy(ssysparam->x_range_type, sbuff);
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "x_range") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->x_range = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "smooth") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->smooth = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "initDist1") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->initDist1 = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "initDist2") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->initDist2 = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "searchReg") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->searchReg = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		/* iteration parameters; */
		else if ( strcmp(buffer, "tol") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->tol = dbuff;				// load coefficient;
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->tol *= pow(10, dbuff);		// load index;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "tolham") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->tolham = dbuff;				// load coefficient;
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->tolham *= pow(10, dbuff);		// load index;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "step_size") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->step_size = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "step_min") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->step_min = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "step_max") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->step_max = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "iter_load") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->iter_load = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "iter_max") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->iter_max = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "print_step") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->print_step = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "save_step") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->save_step = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "save_type") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%s", sbuff);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			strcpy(ssysparam->save_type, sbuff);
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		/* some iteration parameters for Newton-PCG method; */
		else if ( strcmp(buffer, "bdf_tol") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->bdf_tol = dbuff;				// load coefficient;
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->bdf_tol *= pow(10, dbuff);	// load index;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		/* some iteration parameters for Newton-PCG method; */
		else if ( strcmp(buffer, "bdf_step_size") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->bdf_step_size = dbuff;				// load coefficient;
			val = fscanf(fp, "%lf", &(dbuff));
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		/* plotting parameters; */
		else if ( strcmp(buffer, "y_start") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->y_start = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "z_start") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->z_start = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "y_range") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->y_range = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "z_range") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%lf", &(dbuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->z_range = dbuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "y_num") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->y_num = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "z_num") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->z_num = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
    }
    
    fclose(fp);

#if DEBUG_MODE > 1
    printf("### DEBUG: Reading input (interface) status = %d\n", status);
#endif
}


/**
 * \brief	Copy data from stu_system_param to stu_bulk_param;
 *
 * \param	ssysparam			Input data;
 * \param	sbulkparam			Save data;
 */
void fn_param_copy_system_to_bulk (stu_system_param	*ssysparam,
								stu_bulk_param		*sbulkparam)
{
	/* copy model parameters; */
	sbulkparam->scale_num	= ssysparam->scale_num;
	sbulkparam->scale_val = fn_tvec_init_g <double> (sbulkparam->scale_num);
	sbulkparam->scale_val.row = 1;	sbulkparam->scale_val.col = sbulkparam->scale_num;
	checkCudaErrors( cudaMemcpy(sbulkparam->scale_val.val, ssysparam->scale_val.val, ssysparam->scale_num*sizeof(double), cudaMemcpyDeviceToDevice) );
	sbulkparam->model_xi	= ssysparam->model_xi;
	sbulkparam->model_tau	= ssysparam->model_tau;
	sbulkparam->model_gamma	= ssysparam->model_gamma;
	sbulkparam->model_kappa	= ssysparam->model_kappa;
}


/**
 * \brief	Save input parameters;
 *
 * \param	sbulkparam1		Input parameters about the left bulk phase;
 * \param	sbulkparam2		Input parameters about the right bulk phase;
 * \param	ssysparam		Input parameters about the interface system;
 *
 */
void fn_param_save (	stu_bulk_param		*sbulkparam1,
						stu_bulk_param		*sbulkparam2,
						stu_system_param	*ssysparam,
						const	char		*key )
{
	/* file for saving parameters; */
	char fname[FILELEN];
	sprintf(fname, "%s/parameter_%s.dat", rsltDir, key);

	/* save parameters; */
	FILE *fp = fopen(fname, "w");
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n");
	fprintf(fp, "#		input parameters: interface framework			#\n");
	fprintf(fp, "#		lines starting with # are comments				#\n");
	fprintf(fp, "#		must have spaces around the equal sign \"=\"		#\n");
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n\n");
	fprintf(fp, "## the type of main code, including\n");
	fprintf(fp, "##      stable_system:  stable interface system;\n");
	fprintf(fp, "##      stable_bulk1:   stable left  bulk phase;\n");
	fprintf(fp, "##      stable_bulk2:   stable right bulk phase;\n");
	fprintf(fp, "##      proj_bulk1:     project left bulk phase;\n");
	fprintf(fp, "##      proj_bulk2:     project right bulk phase;\n");
	fprintf(fp, "##      com_bulk1:      left  bulk phase in the common space;\n");
	fprintf(fp, "##      com_bulk2:      right bulk phase in the common space;\n");
	fprintf(fp, "##      com_projmat:    the common projection matrix;\n");
	fprintf(fp, "##      disp_density:   display densities according the files;\n\n");
	fprintf(fp, "main_type\t\t\t= %s\n\n\n", main_type);
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n");
	fprintf(fp, "#		model parameters including length scales	    #\n");
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n\n");
	fprintf(fp, "model_type\t\t\t= %s", model_type);
	fprintf(fp, "\t\t\t\t\t# the type of Landau model;\n");
	fprintf(fp, "print_level\t\t\t= %d", ssysparam->print_level);
	fprintf(fp, "\t\t\t\t\t\t# 0 is not displayed;\n\n");
	fprintf(fp, "scale_num\t\t\t= %d", ssysparam->scale_num);
	fprintf(fp, "\t\t\t\t\t\t# the number of length scales;\n");
	fprintf(fp, "## the values of length scale;\n");
	fprintf(fp, "scale_val\t\t\t= ");
	for ( int i = 0; i < ssysparam->scale_num; i++ )
		fprintf(fp, "% .15f\t", ssysparam->scale_val_c[i]);
	fprintf(fp, "\n\n");
	fprintf(fp, "model_xi\t\t\t= % .15f", ssysparam->model_xi);
	fprintf(fp, "\t# the penalty factor;\n");
	fprintf(fp, "model_tau\t\t\t= % .15f", ssysparam->model_tau);
	fprintf(fp, "\t# the coefficient before quadratic term;\n");
	fprintf(fp, "model_gamma\t\t\t= % .15f", ssysparam->model_gamma);
	fprintf(fp, "\t# the coefficient before cubic term;\n");
	fprintf(fp, "model_kappa\t\t\t= % .15f", ssysparam->model_kappa);
	fprintf(fp, "\t# the coefficient before quartic term;\n\n\n");
	fn_stu_bulk_param_save (sbulkparam1, fp);		// the left bulk phase;
	fn_stu_bulk_param_save (sbulkparam2, fp);		// the right bulk phase;
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n");
	fprintf(fp, "#			spatial discrete parameters					#\n");
	fprintf(fp, "#		parameters for interface framework				#\n");
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n\n");
	fprintf(fp, "GJP_degree\t\t= %d", ssysparam->GJP_degree);
	fprintf(fp, "\t\t\t\t\t# the degree of General Jacobi Polynomial up to GJP_degree;\n");
	fprintf(fp, "LGL_num\t\t\t= %d", ssysparam->LGL_num);
	fprintf(fp, "\t\t\t\t\t# the number of Legendre Gauss+Lobatto points; i.e. discrete x;\n");
	fprintf(fp, "Four_num\t\t= %d", ssysparam->Four_num);
	fprintf(fp, "\t\t\t\t\t# the number of Fourier discrete points along each direction;\n\n");
	fprintf(fp, "x_range\t\t\t= %.20e", ssysparam->x_range);
	fprintf(fp, "\t# the distance between the two anchoring planes; (* 2);\n");
	fprintf(fp, "smooth\t\t\t= %.15e", ssysparam->smooth);
	fprintf(fp, "\t# the smooth constant to connect the two bulk phases;\n");
	fprintf(fp, "initDist1\t\t= % .15e", ssysparam->initDist1);
	fprintf(fp, "\t# the end position of the left bulk phase (initial value);\n");
	fprintf(fp, "initDist2\t\t= % .15e", ssysparam->initDist2);
	fprintf(fp, "\t# the end position of the right bulk phase (initial value);\n");
	fprintf(fp, "searchReg\t\t= %d", ssysparam->searchReg);
	fprintf(fp, "\t# the searching range in the computation of common 'rotateProjBoxMat';\n\n\n");
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n");
	fprintf(fp, "#		iteration parameters for interface framework	#\n");
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n\n");
	fprintf(fp, "tol\t\t\t\t= %.15e", ssysparam->tol);
	fprintf(fp, "\t# the maximal tolerance error;\n");
	fprintf(fp, "tolham\t\t\t\t= %.15e", ssysparam->tolham);
	fprintf(fp, "\t# the maximal tolerance error of Hamilton;\n");
	fprintf(fp, "step_size\t\t= %.15e", ssysparam->step_size);
	fprintf(fp, "\t# the time steeping size;\n");
	fprintf(fp, "step_min\t\t= %.15e", ssysparam->step_min);
	fprintf(fp, "\t# the lower bound of time steeping size;\n");
	fprintf(fp, "step_max\t\t= %.15e", ssysparam->step_max);
	fprintf(fp, "\t# the upper bound of time steeping size;\n");
	fprintf(fp, "iter_load\t\t= %d", ssysparam->iter_load);
	fprintf(fp, "\t\t\t\t\t# the loading iterator;\n");
	fprintf(fp, "iter_max\t\t= %d", ssysparam->iter_max);
	fprintf(fp, "\t\t\t\t\t# the maximal iterator;\n");
	fprintf(fp, "print_step\t\t= %d", ssysparam->print_step);
	fprintf(fp, "\t\t\t\t\t# the stepping size for printing data;\n");
	fprintf(fp, "save_step\t\t= %d", ssysparam->save_step);
	fprintf(fp, "\t\t\t\t\t# the stepping size for saving data;\n");
	fprintf(fp, "save_type\t\t= %s", ssysparam->save_type);
	fprintf(fp, "\t\t\t\t\t# the type of saving data; \n");
	fprintf(fp, "\t\t\t\t\t\t\t\t\t\t# followed by Fourier coefficient, density, plane wave;\n");
	fprintf(fp, "\t\t\t\t\t\t\t\t\t\t# y: yes; n: no;\n\n\n");
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n");
	fprintf(fp, "#		iteration parameters for PCG_BDF2 method		#\n");
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n\n");
	fprintf(fp, "bdf_tol\t\t\t= %.15e", ssysparam->bdf_tol);
	fprintf(fp, "\t# the maximal tolerance error of end the first-order method;\n");
	fprintf(fp, "bdf_step_size\t= %.15e", ssysparam->bdf_step_size);
	fprintf(fp, "\t# the time steeping size of BDF method;\n");
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n");
	fprintf(fp, "#		plotting parameters for interface framework		#\n");
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n\n");
	fprintf(fp, "y_start\t\t\t= %.15e", ssysparam->y_start);
	fprintf(fp, "\t# the plot starting position along y-direction; (y_start);\n");
	fprintf(fp, "z_start\t\t\t= %.15e", ssysparam->z_start);
	fprintf(fp, "\t# the plot starting position along z-direction; (z_start);\n");
	fprintf(fp, "y_range\t\t\t= %.15e", ssysparam->y_range);
	fprintf(fp, "\t# the plot range along y-direction; (y_range);\n");
	fprintf(fp, "z_range\t\t\t= %.15e", ssysparam->z_range);
	fprintf(fp, "\t# the plot range along z-direction for 3D phases; (z_range);\n");
	fprintf(fp, "y_num\t\t\t= %d", ssysparam->y_num);
	fprintf(fp, "\t\t\t\t\t# the number of discrete points along y-direction;\n");
	fprintf(fp, "z_num\t\t\t= %d", ssysparam->z_num);
	fprintf(fp, "\t\t\t\t\t# the number of discrete points along z-direction;\n");

	if ( strcmp( key, "opt" ) == 0 )
	{
		fprintf(fp, "\n\n#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n");
		fprintf(fp, "#		parameters for the common projection matrix		#\n");
		fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n\n");
		fprintf(fp, "# com_projmat_way = calculate: calculate the common projection matrix;\n");
		fprintf(fp, "# com_projmat_way = direct:    directly input the common projection matrix;\n\n");
		fprintf(fp, "com_projmat_way\t\t= %s\n", ssysparam->com_projmat_way);
		fprintf(fp, "com_projmat_size\t= %d\t%d\n", ssysparam->rotateProjBoxMat.row, 
				ssysparam->rotateProjBoxMat.col);
		fprintf(fp, "com_projmat_mat\t\t= \n");
		fn_matrix_save ( ssysparam->rotateProjBoxMat, fp);
	}
	fclose(fp);
}


/**
 * \brief	Save input parameters about bulk phases;
 *
 * \param	sbulkparam		Input parameters about the bulk phase;
 * \param	fp				The pointer of saving file;
 *
 */
void fn_stu_bulk_param_save (	stu_bulk_param		*sbulkparam,
									FILE			*fp )
{
	int sflag = sbulkparam->sflag;
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n");
	if ( sflag == 1 )
		fprintf(fp, "#			parameters for left bulk phase				#\n");
	else if ( sflag == 2 )
		fprintf(fp, "#			parameters for right bulk phase				#\n");
	fprintf(fp, "#+++++++++++++++++++++++++++++++++++++++++++++++++++++++#\n\n");
	fprintf(fp, "bulk%d_phase\t\t\t= %s", sflag, sbulkparam->phase);
	fprintf(fp, "\t\t\t\t\t# the type of the left bulk phase;\n");
	fprintf(fp, "bulk%d_print_level\t= %d", sflag, sbulkparam->print_level);
	fprintf(fp, "\t\t\t\t\t\t# 0 is not displayed;\n\n");
	fprintf(fp, "bulk%d_motion_order\t= %s", sflag, sbulkparam->motion_order);
	fprintf(fp, "\t\t\t\t\t# the motion order including rotate_transl, transl_rotate;\n");
	fprintf(fp, "bulk%d_rotate_order\t= %s", sflag, sbulkparam->rotate_order);
	fprintf(fp, "\t\t\t\t\t# the rotation order; such as xyz;\n");
	fprintf(fp, "bulk%d_rotate_angle\t= ", sflag);
	for ( int i = 0; i < sbulkparam->rotate_angle_c.len; i++ )
		fprintf(fp, "% .15f\t", sbulkparam->rotate_angle_c.val[i]);
	fprintf(fp, "# rotate bulk phase by 'rotate_order';\n");
	fprintf(fp, "bulk%d_transl_var\t= ", sflag);
	for ( int i = 0; i < sbulkparam->transl_var_c.len; i++ )
		fprintf(fp, "% .15f\t", sbulkparam->transl_var_c.val[i]);
	fprintf(fp, "# translation along x,y,z-direction;\n");
	fprintf(fp, "bulk%d_Four_num\t\t= %d", sflag, sbulkparam->Four_num);
	fprintf(fp, "\t\t\t\t\t\t# the number of Fourier discrete points along each direction;\n");
	fprintf(fp, "bulk%d_enlarge\t\t= %.15f", sflag, sbulkparam->enlarge);
	fprintf(fp, "\t# enlarge the plotting range for bulk phase;\n");
	fprintf(fp, "bulk%d_plot_num\t\t= %d", sflag, sbulkparam->plot_num);
	fprintf(fp, "\t\t\t\t\t# the number of plotting points along each direction;\n\n");
	fprintf(fp, "bulk%d_tol\t\t\t= %.15e", sflag, sbulkparam->tol);
	fprintf(fp, "\t# the maximal tolerance error;\n");
	fprintf(fp, "bulk%d_step_size\t\t= %.15e", sflag, sbulkparam->step_size);
	fprintf(fp, "\t# the time stepping size;\n");
	fprintf(fp, "bulk%d_iter_max\t\t= %d", sflag, sbulkparam->iter_max);
	fprintf(fp, "\t\t\t\t\t# the maximal iterator;\n");
	fprintf(fp, "bulk%d_print_step\t= %d", sflag, sbulkparam->print_step);
	fprintf(fp, "\t\t\t\t\t# the stepping size for printing data;\n");
	fprintf(fp, "bulk%d_save_step\t\t= %d", sflag, sbulkparam->save_step);
	fprintf(fp, "\t\t\t\t\t# the stepping size for saving data;\n");
	fprintf(fp, "bulk%d_save_type\t\t= %s", sflag, sbulkparam->save_type);
	fprintf(fp, "\t\t\t\t\t# the type of saving data;\n");
	fprintf(fp, "\t\t\t\t\t\t\t\t\t\t# followed by Fourier coefficient, density, plane wave;\n");
	fprintf(fp, "\t\t\t\t\t\t\t\t\t\t# y: yes; n: no;\n\n");
	fprintf(fp, "bulk%d_opt_tol\t\t= %.15e", sflag, sbulkparam->opt_tol);
	fprintf(fp, "\t\t# the maximal iterator of optimization;\n");
	fprintf(fp, "bulk%d_opt_iter_max\t= %d", sflag, sbulkparam->opt_iter_max);
	fprintf(fp, "\t\t# the maximal tolerance energy error of optimization;\n");
	fprintf(fp, "bulk%d_opt_save_step\t= %d", sflag, sbulkparam->opt_save_step);
	fprintf(fp, "\t\t# the stepping size for saving data in optimization;\n");
	fprintf(fp, "bulk%d_box_bbType\t= %d", sflag, sbulkparam->box_bbType);
	fprintf(fp, "\t\t# the type of BB stepping size in box optimization;\n");
	fprintf(fp, "bulk%d_box_iter_max\t= %d", sflag, sbulkparam->box_iter_max);
	fprintf(fp, "\t\t# the maximal iterator in box optimization;\n");
	fprintf(fp, "bulk%d_box_step_size\t= %.15e", sflag, sbulkparam->box_step_size);
	fprintf(fp, "\t\t# the initial stepping size in box optimization;\n");
	fprintf(fp, "bulk%d_box_tol\t\t= %.15e", sflag, sbulkparam->box_tol);
	fprintf(fp, "\t\t# the maximal tolerance error in box optimization;\n\n");
	fprintf(fp, "bulk%d_dimPhy\t\t= %d", sflag, sbulkparam->dimPhy);	
	fprintf(fp, "\t\t\t\t\t\t# the dimensionality of physical space;\n");
	fprintf(fp, "bulk%d_dimCpt\t\t= %d", sflag, sbulkparam->dimCpt);	
	fprintf(fp, "\t\t\t\t\t\t# the dimensionality of computational space;\n\n");
	fprintf(fp, "bulk%d_boxType\t\t= %s", sflag, sbulkparam->boxType);
	fprintf(fp, "\t\t\t\t\t# the type of computational box including 'cube', 'cuboid', 'hex';\n");
	fprintf(fp, "bulk%d_rcpBox\t\t= \n", sflag);
	fn_matrix_save ( sbulkparam->rcpBox, fp);
	fprintf(fp, "bulk%d_dirBox\t\t= \n", sflag);
	fn_matrix_save(sbulkparam->dirBox, fp);
	fprintf(fp, "# the projection matrix \n");
	fprintf(fp, "bulk%d_projMat\t\t= \n", sflag);
	fn_matrix_save(sbulkparam->projMat, fp);
	fprintf(fp, "# the rotation matrix \n");
	fprintf(fp, "bulk%d_rotateMat\t\t= \n", sflag);
	fn_matrix_save(sbulkparam->rotateMat, fp);
	fprintf(fp, "# the translation vector \n");
	fprintf(fp, "bulk%d_translVec\t\t= \n", sflag);
	fn_matrix_save(sbulkparam->translVec, fp);
	fprintf(fp, "\n\n# the result of rotateMat' * projMat * rcpBox \n");
	fprintf(fp, "bulk%d_rotateProjBoxMat\t\t= \n", sflag);
	fn_matrix_save(sbulkparam->rotateProjBoxMat, fp);
	fprintf(fp, "# the result of translVec' * projMat * rcpBox \n");
	fprintf(fp, "bulk%d_translProjBoxVec\t\t= \n", sflag);
	fn_matrix_save(sbulkparam->translProjBoxVec, fp);
	fprintf(fp, "\n\n");
}


/**
 * \brief	save matrix;
 *
 * \param	mat			Printing matrix;
 * \param	fp			The pointer of saving file;
 *
 */
void fn_matrix_save  (	tvec<double>	src,	FILE	*fp )
{
	int row = src.row;
	int col = src.col;

	double *src_h = (double*)malloc( sizeof(double) * row * col );
	checkCudaErrors( cudaMemcpy( src_h, src.val, sizeof(double)*row * col, cudaMemcpyDeviceToHost ) );
	
	for ( int i = 0; i < row; i++ )
	{
		fprintf(fp, "\t");
		for ( int j = 0; j < col; j++ )
			fprintf(fp, "\t% .15f", src_h[i*col+j]);
		fprintf(fp, "\n");
	}
	fprintf(fp, "\n");

	free(src_h);
}


/**
 * \brief	Read input parameters from disk file; 
 *			(natural parameters of bulk phases);
 *
 * \param	sbulkparam		Input natural parameters about bulk phases;
 *
 */
void fn_bulk_nature_param_input (stu_bulk_param	*sbulkparam)
{
	char    buffer[STRLEN]; // Note: max number of char for each line!
    int     val;
	int		status = 1;		// 1: success; 0: failure;
    FILE    *fp;
   
	char fname[FILELEN];
	sprintf(fname, "./initData/%s", sbulkparam->phase); // file path;
    fp = fopen(fname,"r");
    if ( fp == NULL )	// invalid file;
	{
		printf("Error using 'bulk_nature_param_input'\n");
		printf("Unable to read file '%s'. No such file or directory.\n", fname);
		return;			// return the default values;
	}
    
    while ( status == 1 )
	{
        int     ibuff;
        double  dbuff;
        char    sbuff[STRLEN];
		char	keyword[WORDLEN];
    
        val = fscanf(fp, "%s", buffer);
        if (val==EOF) break;
        if (val!=1) { status = 0; break; }
        if (buffer[0]=='#' || buffer[0]=='%' || buffer[0]=='|' || buffer[0]=='/')
		{
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
            continue;
        }
    
        /* match keyword and scan for value; */
		/* parameters depending on the bulk phase; */
		if ( strcmp(buffer, "dimPhy") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->dimPhy = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "dimCpt") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->dimCpt = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "nfold") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->nfold = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "boxType") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%s", sbuff);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			strcpy(sbulkparam->boxType, sbuff);
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "boxVal") == 0 ) // reciprocal box (computational box);
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			/* initialization; */
			sbulkparam->rcpBox_c = fn_tmat_init  <double> ( sbulkparam->dimCpt, sbulkparam->dimCpt );
			sbulkparam->rcpBox = fn_tvec_init_g<double> ( sbulkparam->dimCpt * sbulkparam->dimCpt );
			sbulkparam->rcpBox.row = sbulkparam->dimCpt;	sbulkparam->rcpBox.col = sbulkparam->dimCpt;
			fn_tmat_setZero <double> ( sbulkparam->rcpBox_c );
			/* cubic box or hexagonal box; */
			if ( strcmp(sbulkparam->boxType, "cube") == 0 )			// same elements on the diagonal;
			{
				val = fscanf(fp, "%lf", &(dbuff));
				if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
				for ( int i = 0; i < sbulkparam->rcpBox_c.row; i++ )
				{
					sbulkparam->rcpBox_c.val[i][i] = dbuff;
				}
			}
			else if ( strcmp(sbulkparam->boxType, "cuboid") == 0 )	// only diagonal elements;
			{
				for ( int i = 0; i < sbulkparam->rcpBox_c.row; i++ )
				{
					val = fscanf(fp, "%lf", &(dbuff));
					if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
					sbulkparam->rcpBox_c.val[i][i] = dbuff;
				}
			}
			else if ( strcmp(sbulkparam->boxType, "hex") == 0 )		// all elements;
			{
				for ( int i = 0; i < sbulkparam->rcpBox_c.row; i++ )
				{
					for ( int j = 0; j < sbulkparam->rcpBox_c.col; j++ )
					{
						val = fscanf(fp, "%lf", &(dbuff));
						if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
						sbulkparam->rcpBox_c.val[i][j] = dbuff;
					}
				}
			}
			else
			{
				printf("Error setting 'boxType' or 'boxVal' in %s.\n", fname);
				return;			// return the default values;
			}
			fn_2DcpuD_to_1DgpuD ( sbulkparam->rcpBox_c, sbulkparam->rcpBox );
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
	    }
		else if ( strcmp(buffer, "initNum") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			sbulkparam->initNum = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp(buffer, "initVal") == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			/* initialization; */
			sbulkparam->initIndex_c = fn_tmat_init  <int> ( sbulkparam->initNum, sbulkparam->dimCpt );
			sbulkparam->initIndex = fn_tvec_init_g<int> ( sbulkparam->initNum * sbulkparam->dimCpt );
			sbulkparam->initIndex.row = sbulkparam->initNum;	sbulkparam->initIndex.col = sbulkparam->dimCpt;
			sbulkparam->initCoeff_c = fn_tvec_init_c<cufftDoubleComplex> ( sbulkparam->initNum );
			sbulkparam->initCoeff   = fn_tvec_init_g<cufftDoubleComplex> ( sbulkparam->initNum );
			fn_tvec_setZero_complex_c ( sbulkparam->initCoeff_c );
			/* read file to obtain primary spectra; */
			for ( int i = 0; i < sbulkparam->initNum; i++ )
			{
				for ( int j = 0; j < sbulkparam->dimCpt; j++ )
				{
					val = fscanf(fp, "%d", &(ibuff));
					if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
					sbulkparam->initIndex_c.val[i][j] = ibuff;
				}
				val = fscanf(fp, "%lf", &(dbuff));
				if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
				sbulkparam->initCoeff_c.val[i].x = dbuff;
				val = fscanf(fp, "%lf", &(dbuff));
				if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
				sbulkparam->initCoeff_c.val[i].y = dbuff;
			}
			fn_mat2tvec_H2D <int> ( sbulkparam->initIndex_c, sbulkparam->initIndex );
			fn_tvec_H2D <cufftDoubleComplex> ( sbulkparam->initCoeff_c, sbulkparam->initCoeff );
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
	}
    fclose(fp);

#if DEBUG_MODE > 1
    printf("### DEBUG: Reading input (bulk %d) status = %d\n", sbulkparam->sflag, status);
#endif
}


/**
 * \brief	Set the projection matrix;
 *
 * \param	sbulkparam		Return projection matrix;
 *
 */
void fn_obt_projection_matrix (	stu_bulk_param		*sbulkparam )
{
	// memory allocation of projection matrix;
	sbulkparam->projMat = fn_tvec_init_g <double> ( sbulkparam->dimPhy * sbulkparam->dimCpt );
	sbulkparam->projMat.row = sbulkparam->dimPhy;	sbulkparam->projMat.col = sbulkparam->dimCpt;
	fn_Dtvec_setValue (sbulkparam->projMat, 0.0);
	
	// projection matrix for crystals or quasicrystals;
	if ( sbulkparam->projMat.row == sbulkparam->projMat.col )
	{
		fn_Dtvec_setDiagValue (sbulkparam->projMat, 1.0);
	}
	else if ( sbulkparam->projMat.row < sbulkparam->projMat.col )
	{
		if ( sbulkparam->projMat.row == 2 )
		{
			int blockSize = 256;
    		int numBlocks = (sbulkparam->projMat.col + blockSize - 1) / blockSize;
			kernel_obt_projection_matrix <<<numBlocks, blockSize>>> (sbulkparam->projMat.val, sbulkparam->projMat.col, sbulkparam->nfold);
		}
		else
		{
			printf("Error using 'fn_obt_projection_matrix'\n");
			printf("Only consider 'dimPhy = 2' for 'dimPhy < dimCpt'.\n");
		}
	}
	else
	{
		printf("Error using 'fn_obt_projection_matrix'\n");
		printf("'dimPhy' cannot be smaller than 'dimCpt'.\n");
	}
}


__global__ void kernel_obt_projection_matrix (double *projMat, int col, int nfold)
{
	int j = blockIdx.x*blockDim.x + threadIdx.x;
	if ( j < col )
	{
		projMat[0*col+j] = cos(2*PI*j/nfold);
		projMat[1*col+j] = sin(2*PI*j/nfold);
	}
}





/**
 * \brief	Generate the rotation matrix;
 *          Right-multiplying the rotation matrix of the left-hand coordinate system, obtain R^T
 *
 * \param	sbulkparam		Input the rotation angles;
 *
 */
void fn_obt_rotation_matrix (	const char		*fname,
								stu_bulk_param	*sbulkparam )
{
	/* initialization; */
	double theta, cosVal, sinVal;
	tmat<double>rotateMat_c = fn_tmat_init   <double> ( sbulkparam->dimPhy, sbulkparam->dimPhy );
	sbulkparam->rotateMat	= fn_tvec_init_g <double> ( sbulkparam->dimPhy * sbulkparam->dimPhy );
	sbulkparam->rotateMat.row = sbulkparam->dimPhy;	sbulkparam->rotateMat.col = sbulkparam->dimPhy;
	
	/* generate rotation matrix; */
	if ( strcmp(sbulkparam->rotate_order, "direct") == 0 )
	{
		int		sflag = sbulkparam->sflag;
		char    buffer[STRLEN]; // Note: max number of char for each line!
		int     val;
		int		status = 1;		// 1: success; 0: failure;
		FILE    *fp;

		fp = fopen(fname, "r");

		if ( fp == NULL )	// invalid file;
		{
			printf("Error using 'fn_obt_rotation_matrix'\n");
			printf("Unable to read file '%s'. No such file or directory.\n", fname);
			return;			// return the default values;
		}
	 
		while ( status == 1 )
		{
			int     ibuff;
			double  dbuff;
			char    sbuff[STRLEN];
			char	keyword[WORDLEN];
		
			val = fscanf(fp, "%s", buffer);
			if (val==EOF) break;
			if (val!=1) { status = 0; break; }
			if (buffer[0]=='#' || buffer[0]=='%' || buffer[0]=='|' || buffer[0]=='/')
			{
				if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
				continue;
			}
		
			/* match keyword and scan for value; */
			sprintf(keyword, "bulk%d_rotateMat", sflag);
			if ( strcmp(buffer, keyword) == 0 )
			{
				val = fscanf(fp, "%s", buffer);
				if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
				/* directly read rotation matrix; */	
				for ( int i = 0; i < sbulkparam->rotateMat.row; i++ )
				{
					for ( int j = 0; j < sbulkparam->rotateMat.col; j++ )
					{
						val = fscanf(fp, "%lf", &(dbuff));
						if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
						rotateMat_c.val[i][j] = dbuff;
					}
				}
				if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
			}
		}
		fclose(fp);

#if DEBUG_MODE > 1
		printf("### DEBUG: Reading input (bulk %d) status = %d\n", sbulkparam->sflag, status);
#endif
	}
	else
	{
		if ( sbulkparam->dimPhy == 1 )
			rotateMat_c.val[0][0] = 1.0;
		else if ( sbulkparam->dimPhy == 2 )
		{
			theta = sbulkparam->rotate_angle_c.val[0] / 180.0 * PI;	// angle to radians;
			cosVal = cos(theta), sinVal = sin(theta);
			rotateMat_c.val[0][0] = cosVal;
			rotateMat_c.val[0][1] = sinVal;
			rotateMat_c.val[1][0] = -sinVal;
			rotateMat_c.val[1][1] = cosVal;
		}
		else if ( sbulkparam->dimPhy == 3 )
		{
			/* set temporary variables and initialization; */
			tmat<double> rotateMatXYZ  = fn_tmat_init  <double> ( 3, 3 ); // temporary matrix;
			tmat<double> rotateMatRslt = fn_tmat_init  <double> ( 3, 3 ); // product of two matrices;
			fn_tmat_setIdentity <double> ( rotateMat_c );

			/* calculate rotation matrix by the rule 'rotate_order'; */
			for ( int i = 0; i < 3; i++ ) // Rx, Ry, Rz;
			{
				fn_tmat_setIdentity<double> ( rotateMatXYZ );
				theta = sbulkparam->rotate_angle_c.val[i] / 180.0 * PI;	// angle to radian;
				cosVal = cos(theta), sinVal = sin(theta);
				if ( sbulkparam->rotate_order[i] == 'x' || sbulkparam->rotate_order[i] == 'X' )
				{
					rotateMatXYZ.val[1][1] = cosVal;
					rotateMatXYZ.val[1][2] = sinVal;
					rotateMatXYZ.val[2][1] = -sinVal;
					rotateMatXYZ.val[2][2] = cosVal;
				}
				else if ( sbulkparam->rotate_order[i] == 'y' || sbulkparam->rotate_order[i] == 'Y' )
				{
					rotateMatXYZ.val[0][0] = cosVal;
					rotateMatXYZ.val[0][2] = -sinVal;
					rotateMatXYZ.val[2][0] = sinVal;
					rotateMatXYZ.val[2][2] = cosVal;
				}
				else if ( sbulkparam->rotate_order[i] == 'z' || sbulkparam->rotate_order[i] == 'Z' )
				{
					rotateMatXYZ.val[0][0] = cosVal;
					rotateMatXYZ.val[0][1] = sinVal;
					rotateMatXYZ.val[1][0] = -sinVal;
					rotateMatXYZ.val[1][1] = cosVal;
				}
				/**
				 * rotateMatRslt = rotateMat * rotateMatXYZ;
				 * rotateMat = rotateMatRslt to update;
				 */
				fn_tmat_multiply<double> ( rotateMat_c, rotateMatXYZ, rotateMatRslt );
				fn_tmat_copy<double>	 ( rotateMat_c, rotateMatRslt );
			}

			/* memory free; */
			fn_tmat_free <double> ( rotateMatXYZ );
			fn_tmat_free <double> ( rotateMatRslt );
		}
	}
	fn_2DcpuD_to_1DgpuD ( rotateMat_c, sbulkparam->rotateMat );
	fn_tmat_free <double> ( rotateMat_c );
}



/**
 * \brief	Set the translation vector;
 *
 * \param	stu_bulk_param		Input translation in each direction;
 *
 */
void fn_obt_translation_vector (stu_bulk_param	*sbulkparam)
{
 	int dimPhy = sbulkparam->dimPhy;
	sbulkparam->translVec = fn_tvec_init_g<double> ( dimPhy );
	sbulkparam->translVec.row = 1;	sbulkparam->translVec.col = dimPhy;
	checkCudaErrors( cudaMemcpy( sbulkparam->translVec.val, sbulkparam->transl_var_c.val, sizeof(double)*dimPhy, cudaMemcpyHostToDevice ) );
}


/**
 * \brief	Calculate the products of rotateMat, projMat, and rcpBox;
 *
 * \param	sbulkparam		Input rotateMat, projMat, rcpBox;
 *
 */
void fn_obt_rotateProjBox_matrix ( stu_bulk_param	*sbulkparam )
{
	/* load parameters; */
	int dimPhy = sbulkparam->dimPhy;
	int dimCpt = sbulkparam->dimCpt;

	tvec<double> rpTmp = fn_tvec_init_g<double> ( dimPhy * dimCpt );

	double alpha = 1.0;
	double beta  = 0.0;

	/**
	 * calculate rotateMat' * projMat;
	 *		rotateMat:	size is [dimPhy, dimPhy];
	 *		projMat:	size is [dimPhy, dimCpt];
	 * the product is denoted as rpTmp;
	 */
	checkCudaErrors( cublasDgemm( sbulkparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_T, 
									dimCpt, dimPhy, dimPhy, 
									&alpha, sbulkparam->projMat.val, dimCpt, 
											sbulkparam->rotateMat.val, dimPhy, 
									&beta,  rpTmp.val, dimCpt) );

	/**
	 * calculate rotateMat'*projMat*rcpBox;
	 *		i.e. rpTmp * rcpBox;
	 *			rpTmp:	size is [dimPhy, dimCpt];
	 *			rcpBox:	size is [dimCpt, dimCpt];
	 */
	checkCudaErrors( cublasDgemm( sbulkparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, 
									dimCpt, dimPhy, dimCpt, 
									&alpha, sbulkparam->rcpBox.val, dimCpt, 
											rpTmp.val, dimCpt, 
									&beta,  sbulkparam->rotateProjBoxMat.val, dimCpt) );

	/* memory free; */
	fn_tvec_free_g<double> ( rpTmp );
}

/**
 * \brief	Calculate the product of translVec, projMat, rcpBox;
 *
 * \param	sbulkparam		Input translVec, projMat, rcpBox;
 *
 */
void fn_obt_translProjBox_vec (stu_bulk_param	*sbulkparam)
{
	int dimCpt = sbulkparam->dimCpt;
	int dimPhy = sbulkparam->dimPhy;

	double alpha;
	double beta = 0.0;
	
	if ( strcmp(sbulkparam->motion_order, "transl_rotate") == 0 )
	{
		/* initialization; */
		tvec<double> tpTmp = fn_tvec_init_g <double> ( dimCpt );

		/**
		 * calculate -translVec' * projMat; -t'PB
		 *			translVec:	size is [dimPhy, 1];
		 *			projMat:	size is [dimPhy, dimCpt];
		 * ' means transpose;
		 * the product result is denoted as tpTmp;
		 */
		alpha = -1.0;
		checkCudaErrors( cublasDgemm( 	sbulkparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, 
										dimCpt, 1, dimPhy, 
										&alpha, sbulkparam->projMat.val, dimCpt, 
												sbulkparam->translVec.val, dimPhy, 
										&beta,  tpTmp.val, dimCpt) );
		/**
		 * calculate -translVec' * projMat * rcpBox;
		 *			i.e. tpTmp * rcpBox;
		 *				tpTmp:	size is [1, dimCpt];
		 *				rcpBox:	size is [dimCpt, dimCpt];
		 */
		alpha = 1.0;
		checkCudaErrors( cublasDgemm( 	sbulkparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, 
										dimCpt, 1, dimCpt, 
										&alpha, sbulkparam->rcpBox.val, dimCpt, 
												tpTmp.val, dimCpt, 
										&beta,  sbulkparam->translProjBoxVec.val, dimCpt) );
		
		fn_tvec_free_g<double> ( tpTmp );
	}
	else
	{
		/**
		 * calculate -translVec' * rotateProjBoxMat; -t'R'PB
		 *			rotateProjBoxMat = rotateMat'*projMat*rcpBox;
		 *			translVec:	size is [dimPhy, 1];
		 *			rotateProjBoxMat:	size is [dimPhy, dimCpt];
		 * ' means transpose;
		 */
		alpha = -1.0;
		checkCudaErrors( cublasDgemm( 	sbulkparam->cuBlasHandle, CUBLAS_OP_N, CUBLAS_OP_N, 
										dimCpt, 1, dimPhy, 
										&alpha, sbulkparam->rotateProjBoxMat.val, dimCpt, 
												sbulkparam->translVec.val, dimPhy, 
										&beta,  sbulkparam->translProjBoxVec.val, dimCpt) );
	}
}



/**
 * \brief	print input parameters about bulk phases;
 *
 * \param	sbulkparam		Input parameters about bulk phases;
 *
 */
void fn_stu_bulk_param_print (stu_bulk_param	*sbulkparam)
{
	int sflag = sbulkparam->sflag;
	if ( sbulkparam->print_level > 0 )
	{
		if ( sflag == 1 )
			printf("\t The left bulk phase:  %s.\n", sbulkparam->phase);
		else if ( sflag == 2 )
			printf("\t The right bulk phase: %s.\n", sbulkparam->phase);
		else
		{
			printf("Error using 'fn_stu_bulk_param_print'\n");
			printf("sflag must be 1 or 2.\n");
		}
		printf("\t The print level is %d.\n", sbulkparam->print_level);
		printf("\t Dimensionality and symmetry.\n");
		printf("\t ---> The dimensionality of physical space is %d.\n", sbulkparam->dimPhy);
		printf("\t ---> The dimensionality of computational space is %d.\n", sbulkparam->dimCpt);
		printf("\t ---> The symmetry is %d-fold.\n", sbulkparam->nfold);
		printf("\t Rotation and translation.\n");
		printf("\t ---> Motion order is '%s'.\n", sbulkparam->motion_order);
		printf("\t ---> Rotation order is '%s'.\n", sbulkparam->rotate_order);
		printf("\t ---> Counterclockwise rotation angles are \n\t\t ");
		for ( int i = 0; i < sbulkparam->rotate_angle_c.len; i++ )
			printf("% .15f\t", sbulkparam->rotate_angle_c.val[i]);
		printf("\n");
		printf("\t ---> Translation variables are \n\t\t ");
		for ( int i = 0; i < sbulkparam->transl_var_c.len; i++ )
			printf("% .15f\t", sbulkparam->transl_var_c.val[i]);
		printf("\n");
		printf("\t Spatial discretization.\n");
		printf("\t ---> The number of Fourier discrete points along each direction is %d.\n", sbulkparam->Four_num);
		printf("\t ---> The plotting range for bulk phase is [0, %.4f * 2PI].\n", sbulkparam->enlarge);
		printf("\t ---> The number of plotting points along each direction is %d.\n", sbulkparam->plot_num);
		printf("\t Iteration parameters.\n");
		printf("\t ---> The maximal tolerance error is %.15e.\n", sbulkparam->tol);
		printf("\t ---> The time stepping size is %.15e.\n", sbulkparam->step_size);
		printf("\t ---> The maximal iterator is %d.\n", sbulkparam->iter_max);
		printf("\t ---> The stepping size for printing data is %d.\n", sbulkparam->print_step);
		printf("\t ---> The stepping size for saving data is %d.\n", sbulkparam->save_step);
		printf("\t ---> The type of saving data is %s. (y: yes; n: no)\n", sbulkparam->save_type);
		printf("\t Parameters in the box optimization.\n");
		printf("\t ---> The maximal tolerance energy error of optimization is %.15e.\n", sbulkparam->opt_tol);
		printf("\t ---> The maximal iterator of optimization is %d.\n", sbulkparam->opt_iter_max);
		printf("\t ---> The stepping size for saving data in optimization is %d.\n", sbulkparam->opt_save_step);
		printf("\t ---> The type of BB stepping size in box optimization is %d.\n", sbulkparam->box_bbType);
		printf("\t ---> The maximal iterator in box optimization is %d.\n", sbulkparam->box_iter_max);
		printf("\t ---> The initial stepping size in box optimization is %.15e.\n", sbulkparam->box_step_size);
		printf("\t ---> The maximal tolerance error in box optimization is %.15e.\n", sbulkparam->box_tol);
	}
	if ( sbulkparam->print_level > 1 )
	{
		printf("\t Rotation, translation, projection, computational box.\n");
		printf("\t ---> The type of reciprocal box is %s.\n", sbulkparam->boxType);
		printf("\t ---> The reciprocal box is \n");
		fn_matrix_print ( sbulkparam->rcpBox );
		printf("\t ---> The direct box is \n");
		fn_matrix_print ( sbulkparam->dirBox );
		printf("\t ---> The projection matrix is \n");
		fn_matrix_print ( sbulkparam->projMat );
		printf("\t ---> The rotation matrix is \n");
		fn_matrix_print ( sbulkparam->rotateMat );
		printf("\t ---> The translation vector is \n");
		fn_matrix_print ( sbulkparam->translVec );
	}
	if ( sbulkparam->print_level > 2 )
	{
		printf("\t ---> The result of rotateMat' * projMat * rcpBox is \n");
		fn_matrix_print ( sbulkparam->rotateProjBoxMat );
		printf("\t ---> The result of translVec' * projMat * rcpBox is \n");
		printf("\t");
		fn_matrix_print ( sbulkparam->translProjBoxVec );
		printf("\n");
		printf("\t The initial values is \n");
		for ( int i = 0; i < sbulkparam->initNum; i++ )
		{
			printf("\t");
			for ( int j = 0; j < sbulkparam->dimCpt; j++ )
				printf("\t% d", sbulkparam->initIndex_c.val[i][j]);
			printf("\t% .5f", sbulkparam->initCoeff_c.val[i].x);
			printf("\t% .5f", sbulkparam->initCoeff_c.val[i].y);
			printf("\n");
		}
	}
	if ( sbulkparam->print_level > 3 )
	{
		printf("\t ---> The model type is %s.\n", model_type);
		printf("\t ---> The number of length scales is %d.\n", sbulkparam->scale_num);
		printf("\t ---> The values of length scales: ");
		fn_matrix_print ( sbulkparam->scale_val );
		printf("\n");
		printf("\t ---> model_xi    = % .15f.\n", sbulkparam->model_xi);
		printf("\t ---> model_tau   = % .15f.\n", sbulkparam->model_tau);
		printf("\t ---> model_gamma = % .15f.\n", sbulkparam->model_gamma);
		printf("\t ---> model_kappa = % .15f.\n", sbulkparam->model_kappa);
	}
	printf("\n\n");
}


/**
 * \brief	print input parameters about interface system;
 *
 * \param	ssysparam		Input parameters about the interface;
 *
 */
void fn_stu_system_param_print (stu_system_param	*ssysparam)
{
	if ( ssysparam->print_level > 0 )
	{
		printf("\t The interface system.\n");
		printf("\t The print level is %d.\n", ssysparam->print_level);
		printf("\t The model parameters:\n");
		printf("\t ---> The model type is %s.\n", model_type);
		printf("\t ---> The number of length scales is %d.\n", ssysparam->scale_num);
		printf("\t ---> The values of length scales: ");
		for ( int i = 0; i < ssysparam->scale_num; i++ )
			printf("\t% .15f", ssysparam->scale_val_c[i]);
		printf("\n");
		printf("\t ---> model_xi    = % .15f.\n", ssysparam->model_xi);
		printf("\t ---> model_tau   = % .15f.\n", ssysparam->model_tau);
		printf("\t ---> model_gamma = % .15f.\n", ssysparam->model_gamma);
		printf("\t ---> model_kappa = % .15f.\n", ssysparam->model_kappa);
		printf("\t Spatial discrete parameters:\n");
		printf("\t ---> The degree of General Jacobi Polynomial up to %d.\n", ssysparam->GJP_degree);
		printf("\t ---> The number of discrete points along x-direction is %d.\n", ssysparam->LGL_num);
		printf("\t ---> The number of Fourier discrete points along each direction is %d.\n", ssysparam->Four_num);
		printf("\t ---> The distance between the two anchoring planes is % .5e * 2.\n", ssysparam->x_range);
		printf("\t ---> The smooth constant to connect the two bulk phases is % .5e.\n", ssysparam->smooth);
		printf("\t ---> The end position of left bulk phase (initial value) is % .5e.\n", ssysparam->initDist1);
		printf("\t ---> The end position of right bulk phase (initial value) is % .5e.\n", ssysparam->initDist2);
		printf("\t ---> The searching range in the computation of common matrix is %d.\n", ssysparam->searchReg);
		printf("\t Iteration parameters:\n");
		printf("\t ---> The maximal tolerance error is %.6e.\n", ssysparam->tol);
		printf("\t ---> The maximal tolerance error of Hamilton is %.6e.\n", ssysparam->tolham);
		printf("\t ---> The time stepping size is %.6e.\n", ssysparam->step_size);
		printf("\t ---> The lower bound of time stepping size is %.6e.\n", ssysparam->step_min);
		printf("\t ---> The upper bound of time stepping size is %.6e.\n", ssysparam->step_max);
		printf("\t ---> The loading iterator is %d.\n", ssysparam->iter_load);
		printf("\t ---> The maximal iterator is %d.\n", ssysparam->iter_max);
		printf("\t ---> The stepping size for printing data is %d.\n", ssysparam->print_step);
		printf("\t ---> The stepping size for saving data is %d.\n", ssysparam->save_step);
		printf("\t ---> The type of saving data is %s. (y: yes; n: no)\n", ssysparam->save_type);
		printf("\t Plotting parameters:\n");
		printf("\t ---> The plot range along y-direction is [% .5e, % .5e).\n", ssysparam->y_start, ssysparam->y_start + ssysparam->y_range);
		printf("\t ---> The plot range along z-direction is [% .5e, % .5e).\n", ssysparam->z_start, ssysparam->z_start + ssysparam->z_range);
		printf("\t ---> The number of discrete points along y-direction is %d.\n", ssysparam->y_num);
		printf("\t ---> The number of discrete points along z-direction is %d.\n", ssysparam->z_num);
	}
	printf("\n\n");
}


/**
 * \brief	Adjust model parameters to match different models;
 *
 * \param	ssysparam		Input the model parameters and save the modified values;
 *
 */
void fn_adjust_system_model_param	(	stu_system_param		*ssysparam	)
{
	ssysparam->model_xi = pow(ssysparam->model_xi, 2);	// xi^2;
	if ( strcmp(model_type, "LB") == 0 )
	{
		ssysparam->model_tau   *= -1.0;
		ssysparam->model_gamma /= 2.0;
		ssysparam->model_kappa /= 6.0;
	}
}

/**
 * \brief	Read 'com_projmat' from the parameter file;
 */
void fn_obt_com_projmat ( stu_system_param		*ssysparam,
								char			paraFile[FILELEN] )
{
    char    buffer[STRLEN]; // Note: max number of char for each line!
    int     val;
	int		status = 1;		// 1: success; 0: failure;
    FILE    *fp;

    fp = fopen(paraFile, "r");
    if ( fp == NULL )	// invalid file;
	{
		printf("Error using 'fn_obt_com_projmat'.\n");
		printf("Unable to read file '%s'. No such file or directory.\n", paraFile);
	}

    while ( status == 1 )
	{
		int     ibuff;
        double  dbuff;
        char    sbuff[STRLEN];
    
        val = fscanf(fp, "%s", buffer);
        if (val==EOF) break;
        if (val!=1) { status = 0; break; }
        if (buffer[0]=='#' || buffer[0]=='%' || buffer[0]=='|' || buffer[0]=='/')
		{
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
            continue;
        }
    
        /* match keyword and scan for value; */
		if ( strcmp ( buffer, "com_projmat_size" ) == 0 )
		{
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->dimRePhy = ibuff;
			val = fscanf(fp, "%d", &(ibuff));
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			ssysparam->dimReCpt = ibuff;
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
		else if ( strcmp ( buffer, "com_projmat_mat" ) == 0 )
		{
			ssysparam->rotateProjBoxMat_c = fn_tmat_init<double> ( 
					ssysparam->dimRePhy, ssysparam->dimReCpt );
			val = fscanf(fp, "%s", buffer);
			if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
			for ( int i = 0; i < ssysparam->dimRePhy; i++ )
			{
				for ( int j = 0; j < ssysparam->dimReCpt; j++ )
				{
					val = fscanf(fp, "%lf", &(dbuff));
					if (val!=1 || strcmp(buffer,"=")!=0) { status = 0;	break; }
					ssysparam->rotateProjBoxMat_c.val[i][j] = dbuff;
				}
			}
            if (fscanf(fp, "%*[^\n]")) {/* skip rest of line and do nothing */ };
		}
	}
    fclose(fp);

#if DEBUG_MODE > 1
    printf("### DEBUG: Reading input (com_projmat) status = %d\n", status);
#endif
}



/*---------------------------------*/
/*--        End of File          --*/
/*---------------------------------*/
