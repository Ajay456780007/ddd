from Sub_Functions.Read_data import Preprocessing  # importing the preprocessing function from the Read_data module
from Sub_Functions.Analysis import Analysis  # importing the Analysis class from the Sub_Functions directory
from Sub_Functions.ED_Analysis import \
    open_popup  # importing open popup function which is used for the user input for complete execution
from Sub_Functions.Plot import ALL_GRAPH_PLOT  # this is the function used to generate the graphs

DB = ["DB1", "DB2", "DB3"]  # List of databases to be analyzed
# DECISION PART TO TAKE FULL EXECUTION OR NOT
FULL_EXE = open_popup("Do you want the complete execution?")
if FULL_EXE == "Yes":  # IF YES THEN THE IF PART WILL BE EXECUTED

    for i in range(len(DB)):
        # Preprocessing the data.(where the data is read and cleaned and also done feature extraction too)
        # Preprocessing(DB[i])
        # Instances is created for the Analysis class
        TP = Analysis(DB[i])
        # this function calls all the comparative models and performs comparative Analysis
        # TP.COMP_Analysis()
        # Function which performs the performance analysis which involves only the proposed model
        TP.PERF_Analysis()
        # Instance created for the Plot class
        PLOT = ALL_GRAPH_PLOT()
        # This function generates all the graphs for the given database
        # PLOT.GRAPH_RESULT(DB[i])
else:

    for i in range(len(DB)):
        # Instance created for the Plot class
        PLOT = ALL_GRAPH_PLOT()
        # This function generates all the graphs for the given database
        PLOT.GRAPH_RESULT(DB[i])

# python version used 3.8.10
