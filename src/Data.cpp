#include "Data.h"

char main_type[STRLEN];		// the type of the main code;
char model_type[STRLEN];	// the type of the Landau model; LB/LP;
const char *para_flag;		// the serial number of parameters;
char paraDir[FILELEN0];		// the directory about parameters;
char rsltDir[FILELEN0];		// the directory for saving results;
unsigned flags;				// the flag of FFTW;
