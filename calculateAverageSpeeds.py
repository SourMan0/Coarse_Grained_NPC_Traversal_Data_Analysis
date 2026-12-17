import csv
import numpy as np
import ast
IN_FILE = 'importantVals.csv'

inPore = {v: {'version': v, 'vectorRep': [], 'entranceTimes': [], 'exitFromEntranceTimes': [], 'exitTime': [], 'exitedPore?': [], 'maxZ': []} for v in range(1, 261)}

with open(IN_FILE, newline='') as fh:
    reader = csv.reader(fh)
    header = next(reader, None)
    for row in reader:
        if not row:
            continue
        # parse version
        try:
            v = int(float(row[0]))
        except Exception:
            continue
        if inPore[v]['vectorRep'] == []:
            vector_rep = ast.literal_eval(row[2])
            inPore[v]['vectorRep'] = vector_rep
        if v < 1 or v > 260:
            continue
      
                
        # entered: is column 4 (index 3)
        entered = False
        try:
            entered = str(row[3]).strip().lower() == 'true'
        except Exception:
            entered = False

        # time of entrance: column 5 (index 4)
        entrance_time = 0.0
        try:
            entrance_time = ast.literal_eval(row[4])
            exitsFromEntrance = ast.literal_eval(row[-1])
        except Exception:
            entrance_time = []

        if entered:
            inPore[v]['entranceTimes'].append(entrance_time)
            inPore[v]['exitFromEntranceTimes'].append(exitsFromEntrance)
            inPore[v]['maxZ'].append(float(row[7]))
            inPore[v]['exitTime'].append(float(row[6]))
            inPore[v]['exitedPore?'].append(str(row[5]).strip().lower() == 'true')
        # exited: is column 6 (index 5)
        exited = False
        try:
            exited = str(row[5]).strip().lower() == 'true'
        except Exception:
            exited = False

        # time of exit: column 7 (index 6)
        exit_time = 0.0
outFile = 'average_speeds.csv'

with open(outFile, 'w', newline='') as outfh:
    w = csv.writer(outfh)
    w.writerow(['version', 'vector representation', 'average speed through pore', 'strict average speed', 'average hang time fraction', 'numInPore', 'numExited'])
    for v in range(1, 261):
        averageSpeed = []
        strictAverageSpeed = []
        averageHangTime = []
        entrance_times = inPore[v]['entranceTimes']
        exit_times = inPore[v]['exitFromEntranceTimes']
        for i in range(len(entrance_times)):
            ent_times = entrance_times[i]
            ex_times = exit_times[i]
            timeInPore = 0.0
            hangTime = 0.0
            lastStart = 0.0
            lastExit = 0.0
            for j in range(len(ent_times)):
                currStart = ent_times[j]
                if inPore[v]['exitedPore?'][i] and currStart > inPore[v]['exitTime'][i]:
                    break
                if j <= len(ex_times) and ex_times != []:
                    if j > 0:
                        hangTime += currStart - lastExit
                    if j < len(ex_times):
                        lastExit = ex_times[j]
                        timeInPore += lastExit - currStart
                lastStart = currStart
            if inPore[v]['exitedPore?'][i]:
                timeInPore += inPore[v]['exitTime'][i] - lastStart
            elif len(ent_times) > len(ex_times):
                #timeInPore += lastExit - lastStart
                timeInPore += 2000000 - lastStart
            # do nm / ns = maxZ / (timeInPore / )
            strictAverageSpeed.append(inPore[v]['maxZ'][i] / (timeInPore / 100) if timeInPore > 0 else 0.0) # convert to nm/ns
            averageSpeed.append(inPore[v]['maxZ'][i] / ((timeInPore + hangTime) / 100) if (timeInPore + hangTime) > 0 else 0.0) # convert to nm/ns
            averageHangTime.append(hangTime / (timeInPore + hangTime) if (timeInPore + hangTime) > 0 else 0.0)
        avgSpeed = np.mean(averageSpeed) if averageSpeed else 0.0
        strictAvgSpeed = np.mean(strictAverageSpeed) if strictAverageSpeed else 0.0
        avgHangTime = np.mean(averageHangTime) if averageHangTime else 0.0
        w.writerow([v, inPore[v]['vectorRep'], avgSpeed, strictAvgSpeed, avgHangTime, len(averageSpeed), sum(inPore[v]['exitedPore?'])])
        print('Wrote Row for version', v, 'avg speed:', avgSpeed, 'strict avg speed:', strictAvgSpeed, 'avg hang time fraction:', avgHangTime)