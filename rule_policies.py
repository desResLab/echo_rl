"""Rule-based Policies 1-6."""
import math


class RulePolicies:
    def _rule_action(self, action_index):
        state_patients_before = [
            self._ontime_waiting_fetal_patients(),
            self._late_waiting_fetal_patients(),
            self._early_waiting_fetal_patients(),
            self._ontime_waiting_nonfetal_patients(),
            self._late_waiting_nonfetal_patients(),
            self._early_waiting_nonfetal_patients()
            ]
        # For patients arrive early, if the time reaches their schedule time, change their status to waiting on time
        # and the arrival time changes to the schedule time
        #Create three lists to store patients arrive late, arrive ontime and arrive early
        patients_late = []
        patients_ontime = []
        patients_early = []
        for patient in self.state['patients']:
            if patient['status'] == 'waiting(late)':
                patients_late.append(patient)
            elif patient['status'] == 'waiting(ontime)':
                patients_ontime.append(patient)
            elif patient['status'] == 'waiting(early)':
                patients_early.append(patient)

        if action_index == 1:
            # store all the available sonographers who can do fetal test into a list
            sonographer_fetal_available = [sonographer for sonographer in self.state['sonographers']
                                           if (sonographer['fetal'] in ['yes', 'yes (reserved)']) and (
                                                       sonographer['status'] == 'available')]
            # store all the available rooms for fetal tests into a list
            room_fetal_available = [room for room in self.state['rooms']
                                    if (room['fetal'] in ['yes', 'yes (reserved)']) and (room['status'] == 'available')]
            # store all the available sonographers
            sonographer_available = [sonographer for sonographer in self.state['sonographers']
                                     if sonographer['status'] == 'available']
            # store all the available rooms
            room_available = [room for room in self.state['rooms']
                              if room['status'] == 'available']

            # deal with ontime waiting patients first
            if patients_ontime != []:
                while True:
                    if patients_ontime == []:
                        break
                    # single out the nonfetal patients,
                    nonfetal_patients = [patient for patient in patients_ontime if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_ontime, key=lambda x: (self.env.now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (self.env.now - x['Schedule time']))
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if there is available fetal room and available sonographer
                        if room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice([sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_ontime.remove(max_waiting_patient)
                            room_fetal_available.remove(room)
                            sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            sonographer_available.remove(sonographer)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients,
                                                          key=lambda x: (self.env.now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (
                                                                      self.env.now - x['Schedule time']))
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice([sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_ontime.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                room_available.remove(room)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            sonographer_available.remove(sonographer)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            nonfetal_patients.remove(max_waiting_patient)
                            patients_ontime.remove(max_waiting_patient)
                            self._start_exam(sonographer_num, room_num, patient_num)
                        else:
                            break

            # Then deal with late waiting patients
            if patients_late != []:
                while True:
                    if patients_late == []:
                        break
                    # single out the nonfetal patients
                    nonfetal_patients = [patient for patient in patients_late if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_late, key=lambda x: self.env.now - x['priority_time'])
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if there is available fetal room and available sonographer
                        if room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice([sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_late.remove(max_waiting_patient)
                            room_fetal_available.remove(room)
                            sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            sonographer_available.remove(sonographer)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients,
                                                                   key=lambda x: self.env.now - x['priority_time'])
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_late.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                room_available.remove(room)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            sonographer_available.remove(sonographer)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            nonfetal_patients.remove(max_waiting_patient)
                            patients_late.remove(max_waiting_patient)
                            self._start_exam(sonographer_num, room_num, patient_num)
                        else:
                            break
        elif action_index == 2:
            # store all the available sonographers who can do fetal test into a list
            sonographer_fetal_available = [sonographer for sonographer in self.state['sonographers']
                                           if (sonographer['fetal'] in ['yes', 'yes (reserved)']) and (
                                                       sonographer['status'] == 'available')]
            # store all the available rooms for fetal tests into a list
            room_fetal_available = [room for room in self.state['rooms']
                                    if (room['fetal'] in ['yes', 'yes (reserved)']) and (room['status'] == 'available')]
            # store all the available sonographers
            sonographer_available = [sonographer for sonographer in self.state['sonographers']
                                     if sonographer['status'] == 'available']
            # store all the available rooms
            room_available = [room for room in self.state['rooms']
                              if room['status'] == 'available']

            # deal with ontime waiting patients first
            if patients_ontime != []:
                while True:
                    if patients_ontime == []:
                        break
                    # single out the nonfetal patients,
                    nonfetal_patients = [patient for patient in patients_ontime if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_ontime, key=lambda x: (self.env.now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (self.env.now - x['Schedule time']))
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if there is available fetal room and available sonographer
                        if room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice([sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_ontime.remove(max_waiting_patient)
                            room_fetal_available.remove(room)
                            sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            sonographer_available.remove(sonographer)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients, key=lambda x: (self.env.now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (self.env.now - x['Schedule time']))
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_ontime.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                room_available.remove(room)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            sonographer_available.remove(sonographer)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            nonfetal_patients.remove(max_waiting_patient)
                            patients_ontime.remove(max_waiting_patient)
                            self._start_exam(sonographer_num, room_num, patient_num)
                        else:
                            break

            # Then deal with late waiting patients
            if patients_late != []:
                while True:
                    if patients_late == []:
                        break
                    # single out the nonfetal patients
                    nonfetal_patients = [patient for patient in patients_late if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_late, key=lambda x: self.env.now - x['priority_time'])
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if there is available fetal room and available sonographer
                        if room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice([sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_late.remove(max_waiting_patient)
                            room_fetal_available.remove(room)
                            sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            sonographer_available.remove(sonographer)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients,
                                                                   key=lambda x: self.env.now - x['priority_time'])
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_late.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                room_available.remove(room)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            sonographer_available.remove(sonographer)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            nonfetal_patients.remove(max_waiting_patient)
                            patients_late.remove(max_waiting_patient)
                            self._start_exam(sonographer_num, room_num, patient_num)
                        else:
                            break
            # Then deal with patients arrived early
            if patients_early != []:
                while True:
                    if patients_early == []:
                        break
                    # single out the nonfetal patients
                    nonfetal_patients = [patient for patient in patients_early if
                                         patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_early,
                                              key=lambda x: self.env.now - x['Schedule time'])
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if there is available fetal room and available sonographer
                        if room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice(
                                [sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_early.remove(max_waiting_patient)
                            room_fetal_available.remove(room)
                            sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            sonographer_available.remove(sonographer)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients,
                                                                   key=lambda x: self.env.now - x[
                                                                       'Schedule time'])
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_early.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                room_available.remove(room)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            sonographer_available.remove(sonographer)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            nonfetal_patients.remove(max_waiting_patient)
                            patients_early.remove(max_waiting_patient)
                            self._start_exam(sonographer_num, room_num, patient_num)
                        else:
                            break
        elif action_index == 3:
            # determine if the reserved fetal echo resources can be used for general use
            add = True
            if self.env.now <= self.cfg['close']:
                for patient in self.state['patients']:
                    if patient['fetal'] == 'yes' and patient['status'] not in ['testing', 'done']:
                        add = False
            else:
                for patient in self.state['patients']:
                    if patient['fetal'] == 'yes' and patient['status'] in ['waiting(ontime)', 'waiting(late)', 'waiting(early)']:
                        add = False
            sonographer_fetal_reserved = next(
                (sonographer for sonographer in self.state['sonographers'] if
                 sonographer['fetal'] == 'yes (reserved)'),
                None)
            # get the reserved fetal room
            room_fetal_reserved = next(
                (room for room in self.state['rooms'] if room['fetal'] == 'yes (reserved)'),
                None)
            # First deal with the patients arrived on time
            # get the reserved fetal sonographer
            # store all the available sonographers who can do fetal test into a list
            sonographer_fetal_available = [sonographer for sonographer in self.state['sonographers'] if
                                           sonographer['fetal'] == 'yes' and sonographer['status'] == 'available']
            if sonographer_fetal_reserved['status'] == 'available' and add == True:
                sonographer_fetal_available.append(sonographer_fetal_reserved)
            # store all the available rooms for fetal tests into a list
            room_fetal_available = [room for room in self.state['rooms'] if
                                    room['fetal'] == 'yes' and room['status'] == 'available']
            if room_fetal_reserved['status'] == 'available' and add == True:
                room_fetal_available.append(room_fetal_reserved)
            # store all the available sonographers
            sonographer_available = [sonographer for sonographer in self.state['sonographers'] if
                                     sonographer['fetal'] != 'yes (reserved)' and sonographer['status'] == 'available']
            if sonographer_fetal_reserved['status'] == 'available' and add == True:
                sonographer_available.append(sonographer_fetal_reserved)
            # store all the available rooms e
            room_available = [room for room in self.state['rooms'] if
                               room['fetal'] != 'yes (reserved)' and room['status'] == 'available']
            if room_fetal_reserved['status'] == 'available' and add == True:
                room_available.append(room_fetal_reserved)
            # deal with ontime waiting patients
            if patients_ontime != []:
                while patients_ontime != []:
                    # get the reserved fetal sonographer
                    # single out the fetal patients
                    fetal_patients = [patient for patient in patients_ontime if patient['fetal'] == 'yes']
                    # single out the nonfetal patients
                    nonfetal_patients = [patient for patient in patients_ontime if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_ontime, key=lambda x: (self.env.now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (self.env.now - x['Schedule time']))
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if the reserved sonographer and room are available
                        if sonographer_fetal_reserved['status'] == 'available' and room_fetal_reserved[
                            'status'] == 'available':
                            sonographer_num = sonographer_fetal_reserved['sonographer number']
                            room_num = room_fetal_reserved['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_ontime.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if sonographer_fetal_reserved in sonographer_fetal_available:
                                sonographer_fetal_available.remove(sonographer_fetal_reserved)
                                sonographer_available.remove(sonographer_fetal_reserved)
                            if room_fetal_reserved in room_fetal_available:
                                room_fetal_available.remove(room_fetal_reserved)
                                room_available.remove(room_fetal_reserved)
                        # if the reserved fetal sonographer is available, but the reserved fetal room isn't available
                        elif sonographer_fetal_reserved['status'] == 'available' and room_fetal_available != []:
                            sonographer_num = sonographer_fetal_reserved['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            room_fetal_reserved['fetal'] = 'yes'
                            self.state['rooms'][room_num]['fetal'] = 'yes (reserved)'
                            room_fetal_reserved = self.state['rooms'][room_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            room_fetal_available.remove(room)
                            room_available.remove(room)
                            patients_ontime.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if sonographer_fetal_reserved in sonographer_fetal_available:
                                sonographer_fetal_available.remove(sonographer_fetal_reserved)
                                sonographer_available.remove(sonographer_fetal_reserved)
                        # if the reserved fetal room is available, but the reserved fetal sonographer isn't available
                        elif room_fetal_reserved['status'] == 'available' and sonographer_fetal_available != []:
                            room_num = room_fetal_reserved['room number']
                            sonographer = self._choice(
                                [sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            patient_num = max_waiting_patient['patient number']
                            sonographer_fetal_reserved['fetal'] = 'yes'
                            self.state['sonographers'][sonographer_num]['fetal'] = 'yes (reserved)'
                            sonographer_fetal_reserved = self.state['sonographers'][sonographer_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_fetal_available.remove(sonographer)
                            sonographer_available.remove(sonographer)
                            patients_ontime.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if room_fetal_reserved in room_fetal_available:
                                room_fetal_available.remove(room_fetal_reserved)
                                room_available.remove(room_fetal_reserved)
                        # if there is available fetal room and available sonographer but none of the reserved is available
                        elif room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice(
                                [sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            sonographer_fetal_reserved['fetal'] = 'yes'
                            room_fetal_reserved['fetal'] = 'yes'
                            self.state['sonographers'][sonographer_num]['fetal'] = 'yes (reserved)'
                            sonographer_fetal_reserved = self.state['sonographers'][sonographer_num]
                            self.state['rooms'][room_num]['fetal'] = 'yes (reserved)'
                            room_fetal_reserved = self.state['rooms'][room_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_fetal_available.remove(sonographer)
                            sonographer_available.remove(sonographer)
                            room_fetal_available.remove(room)
                            room_available.remove(room)
                            patients_ontime.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients, key=lambda x: (self.env.now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (self.env.now - x['Schedule time']))
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_ontime.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                room_available.remove(room)
                                if sonographer['fetal'] in ['yes','yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                if room['fetal'] in ['yes','yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_available.remove(sonographer)
                            room_available.remove(room)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            patients_ontime.remove(max_waiting_patient)
                            nonfetal_patients.remove(max_waiting_patient)
                        elif fetal_patients != []:
                            for patient in patients_ontime:
                                if patient['fetal'] == 'no':
                                    patients_ontime.remove(patient)
                        else:
                            break
            # Then deal with patients arrived late
            if patients_late != []:
                while patients_late != []:
                    fetal_patients = [patient for patient in patients_late if patient['fetal'] == 'yes']
                    # single out the nonfetal patients
                    nonfetal_patients = [patient for patient in patients_late if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_late, key=lambda x: self.env.now - x['priority_time'])
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if the reserved sonographer and room are available
                        if sonographer_fetal_reserved['status'] == 'available' and room_fetal_reserved[
                            'status'] == 'available':
                            sonographer_num = sonographer_fetal_reserved['sonographer number']
                            room_num = room_fetal_reserved['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_late.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if sonographer_fetal_reserved in sonographer_fetal_available:
                                sonographer_fetal_available.remove(sonographer_fetal_reserved)
                                sonographer_available.remove(sonographer_fetal_reserved)
                            if room_fetal_reserved in room_fetal_available:
                                room_fetal_available.remove(room_fetal_reserved)
                                room_available.remove(room_fetal_reserved)
                        # if the reserved fetal sonographer is available, but the reserved fetal room isn't available
                        elif sonographer_fetal_reserved['status'] == 'available' and room_fetal_available != []:
                            sonographer_num = sonographer_fetal_reserved['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            room_fetal_reserved['fetal'] = 'yes'
                            self.state['rooms'][room_num]['fetal'] = 'yes (reserved)'
                            room_fetal_reserved = self.state['rooms'][room_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            room_fetal_available.remove(room)
                            room_available.remove(room)
                            patients_late.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if sonographer_fetal_reserved in sonographer_fetal_available:
                                sonographer_fetal_available.remove(sonographer_fetal_reserved)
                                sonographer_available.remove(sonographer_fetal_reserved)
                        # if the reserved fetal room is available, but the reserved fetal sonographer isn't available
                        elif room_fetal_reserved['status'] == 'available' and sonographer_fetal_available != []:
                            room_num = room_fetal_reserved['room number']
                            sonographer = self._choice(
                                [sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            patient_num = max_waiting_patient['patient number']
                            sonographer_fetal_reserved['fetal'] = 'yes'
                            self.state['sonographers'][sonographer_num]['fetal'] = 'yes (reserved)'
                            sonographer_fetal_reserved = self.state['sonographers'][sonographer_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_fetal_available.remove(sonographer)
                            sonographer_available.remove(sonographer)
                            patients_late.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if room_fetal_reserved in room_fetal_available:
                                room_fetal_available.remove(room_fetal_reserved)
                                room_available.remove(room_fetal_reserved)
                        # if there is available fetal room and available sonographer but none of the reserved is available
                        elif room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice(
                                [sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            sonographer_fetal_reserved['fetal'] = 'yes'
                            room_fetal_reserved['fetal'] = 'yes'
                            self.state['sonographers'][sonographer_num]['fetal'] = 'yes (reserved)'
                            sonographer_fetal_reserved = self.state['sonographers'][sonographer_num]
                            self.state['rooms'][room_num]['fetal'] = 'yes (reserved)'
                            room_fetal_reserved = self.state['rooms'][room_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_fetal_available.remove(sonographer)
                            sonographer_available.remove(sonographer)
                            room_fetal_available.remove(room)
                            room_available.remove(room)
                            patients_late.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients, key=lambda x: self.env.now - x['priority_time'])
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_late.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                room_available.remove(room)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_available.remove(sonographer)
                            room_available.remove(room)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            patients_late.remove(max_waiting_patient)
                            nonfetal_patients.remove(max_waiting_patient)
                        elif fetal_patients != []:
                            for patient in patients_late:
                                if patient['fetal'] == 'no':
                                    patients_late.remove(patient)
                        else:
                            break
        elif action_index == 4:
            # determine if the reserved fetal echo resources can be used for general use
            add = True
            if self.env.now <= self.cfg['close']:
                for patient in self.state['patients']:
                    if patient['fetal'] == 'yes' and patient['status'] not in ['testing', 'done']:
                        add = False
            else:
                for patient in self.state['patients']:
                    if patient['fetal'] == 'yes' and patient['status'] in ['waiting(ontime)', 'waiting(late)', 'waiting(early)']:
                        add = False
            sonographer_fetal_reserved = next(
                (sonographer for sonographer in self.state['sonographers'] if
                 sonographer['fetal'] == 'yes (reserved)'),
                None)
            # get the reserved fetal room
            room_fetal_reserved = next(
                (room for room in self.state['rooms'] if room['fetal'] == 'yes (reserved)'),
                None)
            # First deal with the patients arrived on time
            # get the reserved fetal sonographer
            # store all the available sonographers who can do fetal test into a list except the reserved one
            sonographer_fetal_available = [sonographer for sonographer in self.state['sonographers'] if
                                           sonographer['fetal'] == 'yes' and sonographer['status'] == 'available']
            if sonographer_fetal_reserved['status'] == 'available' and add == True:
                sonographer_fetal_available.append(sonographer_fetal_reserved)
            # store all the available rooms for fetal tests into a list except the reserved one
            room_fetal_available = [room for room in self.state['rooms'] if
                                    room['fetal'] == 'yes' and room['status'] == 'available']
            if room_fetal_reserved['status'] == 'available' and add == True:
                room_fetal_available.append(room_fetal_reserved)
            # store all the available sonographers except the reserved one for fetal
            sonographer_available = [sonographer for sonographer in self.state['sonographers'] if
                                     sonographer['fetal'] != 'yes (reserved)' and sonographer['status'] == 'available']
            if sonographer_fetal_reserved['status'] == 'available' and add == True:
                sonographer_available.append(sonographer_fetal_reserved)
            # store all the available rooms except the reserved one for fetal
            room_available = [room for room in self.state['rooms'] if
                               room['fetal'] != 'yes (reserved)' and room['status'] == 'available']
            if room_fetal_reserved['status'] == 'available' and add == True:
                room_available.append(room_fetal_reserved)
            # deal with ontime waiting patients
            if patients_ontime != []:
                while patients_ontime != []:
                    # get the reserved fetal sonographer
                    # single out the fetal patients
                    fetal_patients = [patient for patient in patients_ontime if patient['fetal'] == 'yes']
                    # single out the nonfetal patients
                    nonfetal_patients = [patient for patient in patients_ontime if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_ontime, key=lambda x: (self.env.now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (self.env.now - x['Schedule time']))
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if the reserved sonographer and room are available
                        if sonographer_fetal_reserved['status'] == 'available' and room_fetal_reserved[
                            'status'] == 'available':
                            sonographer_num = sonographer_fetal_reserved['sonographer number']
                            room_num = room_fetal_reserved['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_ontime.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if sonographer_fetal_reserved in sonographer_fetal_available:
                                sonographer_fetal_available.remove(sonographer_fetal_reserved)
                                sonographer_available.remove(sonographer_fetal_reserved)
                            if room_fetal_reserved in room_fetal_available:
                                room_fetal_available.remove(room_fetal_reserved)
                                room_available.remove(room_fetal_reserved)
                        # if the reserved fetal sonographer is available, but the reserved fetal room isn't available
                        elif sonographer_fetal_reserved['status'] == 'available' and room_fetal_available != []:
                            sonographer_num = sonographer_fetal_reserved['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            room_fetal_reserved['fetal'] = 'yes'
                            self.state['rooms'][room_num]['fetal'] = 'yes (reserved)'
                            room_fetal_reserved = self.state['rooms'][room_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            room_fetal_available.remove(room)
                            room_available.remove(room)
                            patients_ontime.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if sonographer_fetal_reserved in sonographer_fetal_available:
                                sonographer_fetal_available.remove(sonographer_fetal_reserved)
                                sonographer_available.remove(sonographer_fetal_reserved)
                        # if the reserved fetal room is available, but the reserved fetal sonographer isn't available
                        elif room_fetal_reserved['status'] == 'available' and sonographer_fetal_available != []:
                            room_num = room_fetal_reserved['room number']
                            sonographer = self._choice(
                                [sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            patient_num = max_waiting_patient['patient number']
                            sonographer_fetal_reserved['fetal'] = 'yes'
                            self.state['sonographers'][sonographer_num]['fetal'] = 'yes (reserved)'
                            sonographer_fetal_reserved = self.state['sonographers'][sonographer_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_fetal_available.remove(sonographer)
                            sonographer_available.remove(sonographer)
                            patients_ontime.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if room_fetal_reserved in room_fetal_available:
                                room_fetal_available.remove(room_fetal_reserved)
                                room_available.remove(room_fetal_reserved)
                        # if there is available fetal room and available sonographer but none of the reserved is available
                        elif room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice(
                                [sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            sonographer_fetal_reserved['fetal'] = 'yes'
                            room_fetal_reserved['fetal'] = 'yes'
                            self.state['sonographers'][sonographer_num]['fetal'] = 'yes (reserved)'
                            sonographer_fetal_reserved = self.state['sonographers'][sonographer_num]
                            self.state['rooms'][room_num]['fetal'] = 'yes (reserved)'
                            room_fetal_reserved = self.state['rooms'][room_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_fetal_available.remove(sonographer)
                            sonographer_available.remove(sonographer)
                            room_fetal_available.remove(room)
                            room_available.remove(room)
                            patients_ontime.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients, key=lambda x: (self.env.now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (self.env.now - x['Schedule time']))
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_ontime.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                room_available.remove(room)
                                if sonographer['fetal'] in ['yes','yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                if room['fetal'] in ['yes','yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_available.remove(sonographer)
                            room_available.remove(room)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            patients_ontime.remove(max_waiting_patient)
                            nonfetal_patients.remove(max_waiting_patient)
                        elif fetal_patients != []:
                            for patient in patients_ontime:
                                if patient['fetal'] == 'no':
                                    patients_ontime.remove(patient)
                        else:
                            break
            # Then deal with patients arrived late
            if patients_late != []:
                while patients_late != []:
                    fetal_patients = [patient for patient in patients_late if patient['fetal'] == 'yes']
                    # single out the nonfetal patients
                    nonfetal_patients = [patient for patient in patients_late if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_late, key=lambda x: self.env.now - x['priority_time'])
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if the reserved sonographer and room are available
                        if sonographer_fetal_reserved['status'] == 'available' and room_fetal_reserved[
                            'status'] == 'available':
                            sonographer_num = sonographer_fetal_reserved['sonographer number']
                            room_num = room_fetal_reserved['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_late.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if sonographer_fetal_reserved in sonographer_fetal_available:
                                sonographer_fetal_available.remove(sonographer_fetal_reserved)
                                sonographer_available.remove(sonographer_fetal_reserved)
                            if room_fetal_reserved in room_fetal_available:
                                room_fetal_available.remove(room_fetal_reserved)
                                room_available.remove(room_fetal_reserved)
                        # if the reserved fetal sonographer is available, but the reserved fetal room isn't available
                        elif sonographer_fetal_reserved['status'] == 'available' and room_fetal_available != []:
                            sonographer_num = sonographer_fetal_reserved['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            room_fetal_reserved['fetal'] = 'yes'
                            self.state['rooms'][room_num]['fetal'] = 'yes (reserved)'
                            room_fetal_reserved = self.state['rooms'][room_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            room_fetal_available.remove(room)
                            room_available.remove(room)
                            patients_late.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if sonographer_fetal_reserved in sonographer_fetal_available:
                                sonographer_fetal_available.remove(sonographer_fetal_reserved)
                                sonographer_available.remove(sonographer_fetal_reserved)
                        # if the reserved fetal room is available, but the reserved fetal sonographer isn't available
                        elif room_fetal_reserved['status'] == 'available' and sonographer_fetal_available != []:
                            room_num = room_fetal_reserved['room number']
                            sonographer = self._choice(
                                [sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            patient_num = max_waiting_patient['patient number']
                            sonographer_fetal_reserved['fetal'] = 'yes'
                            self.state['sonographers'][sonographer_num]['fetal'] = 'yes (reserved)'
                            sonographer_fetal_reserved = self.state['sonographers'][sonographer_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_fetal_available.remove(sonographer)
                            sonographer_available.remove(sonographer)
                            patients_late.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if room_fetal_reserved in room_fetal_available:
                                room_fetal_available.remove(room_fetal_reserved)
                                room_available.remove(room_fetal_reserved)
                        # if there is available fetal room and available sonographer but none of the reserved is available
                        elif room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice(
                                [sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            sonographer_fetal_reserved['fetal'] = 'yes'
                            room_fetal_reserved['fetal'] = 'yes'
                            self.state['sonographers'][sonographer_num]['fetal'] = 'yes (reserved)'
                            sonographer_fetal_reserved = self.state['sonographers'][sonographer_num]
                            self.state['rooms'][room_num]['fetal'] = 'yes (reserved)'
                            room_fetal_reserved = self.state['rooms'][room_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_fetal_available.remove(sonographer)
                            sonographer_available.remove(sonographer)
                            room_fetal_available.remove(room)
                            room_available.remove(room)
                            patients_late.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients, key=lambda x: self.env.now - x['priority_time'])
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_late.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                room_available.remove(room)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_available.remove(sonographer)
                            room_available.remove(room)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            patients_late.remove(max_waiting_patient)
                            nonfetal_patients.remove(max_waiting_patient)
                        elif fetal_patients != []:
                            for patient in patients_late:
                                if patient['fetal'] == 'no':
                                    patients_late.remove(patient)
                        else:
                            break
            # Then deal with patients arrived late
            if patients_early != []:
                while patients_early != []:
                    fetal_patients = [patient for patient in patients_early if patient['fetal'] == 'yes']
                    # single out the nonfetal patients
                    nonfetal_patients = [patient for patient in patients_early if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_early,
                                              key=lambda x: self.env.now - x['Schedule time'])
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if the reserved sonographer and room are available
                        if sonographer_fetal_reserved['status'] == 'available' and room_fetal_reserved[
                            'status'] == 'available':
                            sonographer_num = sonographer_fetal_reserved['sonographer number']
                            room_num = room_fetal_reserved['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_early.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if sonographer_fetal_reserved in sonographer_fetal_available:
                                sonographer_fetal_available.remove(sonographer_fetal_reserved)
                                sonographer_available.remove(sonographer_fetal_reserved)
                            if room_fetal_reserved in room_fetal_available:
                                room_fetal_available.remove(room_fetal_reserved)
                                room_available.remove(room_fetal_reserved)
                        # if the reserved fetal sonographer is available, but the reserved fetal room isn't available
                        elif sonographer_fetal_reserved['status'] == 'available' and room_fetal_available != []:
                            sonographer_num = sonographer_fetal_reserved['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            room_fetal_reserved['fetal'] = 'yes'
                            self.state['rooms'][room_num]['fetal'] = 'yes (reserved)'
                            room_fetal_reserved = self.state['rooms'][room_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            room_fetal_available.remove(room)
                            room_available.remove(room)
                            patients_early.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if sonographer_fetal_reserved in sonographer_fetal_available:
                                sonographer_fetal_available.remove(sonographer_fetal_reserved)
                                sonographer_available.remove(sonographer_fetal_reserved)
                        # if the reserved fetal room is available, but the reserved fetal sonographer isn't available
                        elif room_fetal_reserved['status'] == 'available' and sonographer_fetal_available != []:
                            room_num = room_fetal_reserved['room number']
                            sonographer = self._choice(
                                [sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            patient_num = max_waiting_patient['patient number']
                            sonographer_fetal_reserved['fetal'] = 'yes'
                            self.state['sonographers'][sonographer_num]['fetal'] = 'yes (reserved)'
                            sonographer_fetal_reserved = self.state['sonographers'][sonographer_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_fetal_available.remove(sonographer)
                            sonographer_available.remove(sonographer)
                            patients_early.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                            if room_fetal_reserved in room_fetal_available:
                                room_fetal_available.remove(room_fetal_reserved)
                                room_available.remove(room_fetal_reserved)
                        # if there is available fetal room and available sonographer but none of the reserved is available
                        elif room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice(
                                [sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            sonographer_fetal_reserved['fetal'] = 'yes'
                            room_fetal_reserved['fetal'] = 'yes'
                            self.state['sonographers'][sonographer_num]['fetal'] = 'yes (reserved)'
                            sonographer_fetal_reserved = self.state['sonographers'][sonographer_num]
                            self.state['rooms'][room_num]['fetal'] = 'yes (reserved)'
                            room_fetal_reserved = self.state['rooms'][room_num]
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_fetal_available.remove(sonographer)
                            sonographer_available.remove(sonographer)
                            room_fetal_available.remove(room)
                            room_available.remove(room)
                            patients_early.remove(max_waiting_patient)
                            fetal_patients.remove(max_waiting_patient)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients, key=lambda x: self.env.now - x['Schedule time'])
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_early.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                room_available.remove(room)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            sonographer_available.remove(sonographer)
                            room_available.remove(room)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            patients_early.remove(max_waiting_patient)
                            nonfetal_patients.remove(max_waiting_patient)
                        elif fetal_patients != []:
                            for patient in patients_early:
                                if patient['fetal'] == 'no':
                                    patients_early.remove(patient)
                        else:
                            break

        elif action_index == 5:
            #patient will lose reservation if the patient doesn't show up within 10 mins
            for patient in self.state['patients']:
                if ((self.env.now - patient['Schedule time'] > 10 and patient['status'] == 'incoming') or (patient['status'] == 'waiting(late)')):
                    patient['reservation'] = []
            #resources that can be used to accommodate patients who arrived late
            room_for_everyone = []
            sonographer_for_everyone = []
            # check if any reserved resource can be used to accommodate late waiting patients temporarily
            for pair in self.reserved_fetal_pair:
                add = True
                for patient in self.state['patients']:
                    if patient['Schedule time'] <= self.env.now and patient['reservation'] == pair and patient[
                        'status'] != 'done':
                        add = False
                    if 0 <= patient['Schedule time'] - self.env.now and patient[
                        'Schedule time'] - self.env.now <= self.cfg['reservation_spacing'] and patient['reservation'] == pair and patient[
                        'status'] != 'done':
                        add = False
                if add == True:
                    if self.state['rooms'][pair[0]]['status'] == 'available':
                        room_for_everyone.append(self.state['rooms'][pair[0]])
                    if self.state['sonographers'][pair[1]]['status'] == 'available':
                        sonographer_for_everyone.append(self.state['sonographers'][pair[1]])
            for pair in self.reserved_nonfetal_pair:
                add = True
                for patient in self.state['patients']:
                    if patient['Schedule time'] <= self.env.now and patient['reservation'] == pair and patient[
                        'status'] != 'done':
                        add = False
                    if 0 <= patient['Schedule time'] - self.env.now and patient[
                        'Schedule time'] - self.env.now <= self.cfg['reservation_spacing'] and patient['reservation'] == pair and patient[
                        'status'] != 'done':
                        add = False
                if add == True:
                    if self.state['rooms'][pair[0]]['status'] == 'available':
                        room_for_everyone.append(self.state['rooms'][pair[0]])
                    if self.state['sonographers'][pair[1]]['status'] == 'available':
                        sonographer_for_everyone.append(self.state['sonographers'][pair[1]])
            for room in self.unreserved_room:
                if room['status'] == 'available':
                    room_for_everyone.append(room)
            for sonographer in self.unreserved_sonographer:
                if sonographer['status'] == 'available':
                    sonographer_for_everyone.append(sonographer)
            for patient in self.state['patients']:
                if patient['status'] not in ['waiting(late)', 'testing', 'done', 'incoming'] and patient['reservation'] != []:
                    patient_num = patient['patient number']
                    room_num = patient['reservation'][0]
                    sonographer_num = patient['reservation'][1]
                    #use turn to determine if the patient has to wait for the patient with earlier schedules
                    turn = True
                    #check the patients had reservations before that patient
                    for i in range(patient['patient number']):
                        if self.state['patients'][i]['status'] !='done' and self.state['patients'][i]['reservation'] == patient['reservation'] and (self.state['rooms'][room_num] in room_for_everyone or self.state['sonographers'][sonographer_num] in sonographer_for_everyone):
                            turn = False
                    if self.state['rooms'][room_num]['status'] == 'available' and \
                                self.state['sonographers'][sonographer_num]['status'] == 'available' and turn == True:
                        patient['status'] = 'testing'
                        self.state['rooms'][room_num]['status'] = 'working'
                        self.state['sonographers'][sonographer_num]['status'] = 'working'
                        self._start_exam(sonographer_num, room_num, patient_num)
                        # the pair is now busy: it must not also be offered to late patients in this same step
                        # (a reserved pair is booked at most once per decision)
                        room_for_everyone[:] = [x for x in room_for_everyone if x['room number'] != room_num]
                        sonographer_for_everyone[:] = [x for x in sonographer_for_everyone if x['sonographer number'] != sonographer_num]

            # store all the available sonographers who can do fetal test into a list
            sonographer_fetal_available = [sonographer for sonographer in sonographer_for_everyone
                                           if sonographer['fetal'] in ['yes', 'yes (reserved)']]
            # store all the available rooms for fetal tests into a list
            room_fetal_available = [room for room in room_for_everyone
                                    if room['fetal'] in ['yes', 'yes (reserved)']]
            # store all the available sonographers
            sonographer_available = [sonographer for sonographer in sonographer_for_everyone]
            # store all the available rooms
            room_available = [room for room in room_for_everyone]
            for patient in patients_ontime:
                if patient['reservation'] != [] or patient['status'] == 'testing':
                    patients_ontime.remove(patient)
            # deal with ontime waiting patients first
            if patients_ontime != []:
                while True:
                    if patients_ontime == []:
                        break
                    # single out the nonfetal patients,
                    nonfetal_patients = [patient for patient in patients_ontime if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    # max_waiting_patient = max(patients_ontime, key=lambda x: (self.env.now - x['priority_time']))
                    max_waiting_patient = max(patients_ontime, key=lambda x: (self.env.now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (self.env.now - x['Schedule time']))
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if there is available fetal room and available sonographer
                        if room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice([sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_ontime.remove(max_waiting_patient)
                            room_fetal_available.remove(room)
                            sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            sonographer_available.remove(sonographer)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients,
                                                          key=lambda x: (self.env.now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (
                                                                      self.env.now - x['Schedule time']))
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_ontime.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                room_available.remove(room)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            sonographer_available.remove(sonographer)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            nonfetal_patients.remove(max_waiting_patient)
                            patients_ontime.remove(max_waiting_patient)
                            self._start_exam(sonographer_num, room_num, patient_num)
                        else:
                            break

            # Then deal with late waiting patients
            if patients_late != []:
                while True:
                    if patients_late == []:
                        break
                    # single out the nonfetal patients
                    nonfetal_patients = [patient for patient in patients_late if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_late, key=lambda x: self.env.now - x['priority_time'])
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if there is available fetal room and available sonographer
                        if room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice([sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_late.remove(max_waiting_patient)
                            room_fetal_available.remove(room)
                            sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            sonographer_available.remove(sonographer)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients,
                                                                   key=lambda x: self.env.now - x['priority_time'])
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_late.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                room_available.remove(room)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            sonographer_available.remove(sonographer)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            nonfetal_patients.remove(max_waiting_patient)
                            patients_late.remove(max_waiting_patient)
                            self._start_exam(sonographer_num, room_num, patient_num)
                        else:
                            break

        elif action_index == 6:
            #patient will lose reservation if the patient doesn't show up within 10 mins
            for patient in self.state['patients']:
                if ((self.env.now - patient['Schedule time'] > 10 and patient['status'] == 'incoming') or (patient['status'] == 'waiting(late)')):
                    patient['reservation'] = []
            #resources that can be used to accommodate patients who arrived late
            room_for_everyone = []
            sonographer_for_everyone = []
            # check if any reserved resource can be used to accommodate late waiting patients temporarily
            for pair in self.reserved_fetal_pair:
                add = True
                for patient in self.state['patients']:
                    if patient['Schedule time'] <= self.env.now and patient['reservation'] == pair and patient[
                        'status'] != 'done':
                        add = False
                    if 0 <= patient['Schedule time'] - self.env.now and patient[
                        'Schedule time'] - self.env.now <= self.cfg['reservation_spacing'] and patient['reservation'] == pair and patient[
                        'status'] != 'done':
                        add = False
                if add == True:
                    if self.state['rooms'][pair[0]]['status'] == 'available':
                        room_for_everyone.append(self.state['rooms'][pair[0]])
                    if self.state['sonographers'][pair[1]]['status'] == 'available':
                        sonographer_for_everyone.append(self.state['sonographers'][pair[1]])
            for pair in self.reserved_nonfetal_pair:
                add = True
                for patient in self.state['patients']:
                    if patient['Schedule time'] <= self.env.now and patient['reservation'] == pair and patient[
                        'status'] != 'done':
                        add = False
                    if 0 <= patient['Schedule time'] - self.env.now and patient[
                        'Schedule time'] - self.env.now <= self.cfg['reservation_spacing'] and patient['reservation'] == pair and patient[
                        'status'] != 'done':
                        add = False
                if add == True:
                    if self.state['rooms'][pair[0]]['status'] == 'available':
                        room_for_everyone.append(self.state['rooms'][pair[0]])
                    if self.state['sonographers'][pair[1]]['status'] == 'available':
                        sonographer_for_everyone.append(self.state['sonographers'][pair[1]])
            for room in self.unreserved_room:
                if room['status'] == 'available':
                    room_for_everyone.append(room)
            for sonographer in self.unreserved_sonographer:
                if sonographer['status'] == 'available':
                    sonographer_for_everyone.append(sonographer)
            for patient in self.state['patients']:
                if patient['status'] not in ['waiting(late)', 'testing', 'done', 'incoming'] and patient['reservation'] != []:
                    patient_num = patient['patient number']
                    room_num = patient['reservation'][0]
                    sonographer_num = patient['reservation'][1]
                    #use turn to determine if the patient has to wait for the patient with earlier schedules
                    turn = True
                    #check the patients had reservations before that patient
                    for i in range(patient['patient number']):
                        if self.state['patients'][i]['status'] !='done' and self.state['patients'][i]['reservation'] == patient['reservation'] and (self.state['rooms'][room_num] in room_for_everyone or self.state['sonographers'][sonographer_num] in sonographer_for_everyone):
                            turn = False
                    if self.state['rooms'][room_num]['status'] == 'available' and \
                                self.state['sonographers'][sonographer_num]['status'] == 'available' and turn == True:
                        patient['status'] = 'testing'
                        self.state['rooms'][room_num]['status'] = 'working'
                        self.state['sonographers'][sonographer_num]['status'] = 'working'
                        self._start_exam(sonographer_num, room_num, patient_num)
                        # the pair is now busy: it must not also be offered to late patients in this same step
                        # (a reserved pair is booked at most once per decision)
                        room_for_everyone[:] = [x for x in room_for_everyone if x['room number'] != room_num]
                        sonographer_for_everyone[:] = [x for x in sonographer_for_everyone if x['sonographer number'] != sonographer_num]

            # store all the available sonographers who can do fetal test into a list
            sonographer_fetal_available = [sonographer for sonographer in sonographer_for_everyone
                                           if sonographer['fetal'] in ['yes', 'yes (reserved)']]
            # store all the available rooms for fetal tests into a list
            room_fetal_available = [room for room in room_for_everyone
                                    if room['fetal'] in ['yes', 'yes (reserved)']]
            # store all the available sonographers
            sonographer_available = [sonographer for sonographer in sonographer_for_everyone]
            # store all the available rooms
            room_available = [room for room in room_for_everyone]
            for patient in patients_ontime:
                if patient['reservation'] != [] or patient['status'] == 'testing':
                    patients_ontime.remove(patient)
            # deal with ontime waiting patients first
            if patients_ontime != []:
                while True:
                    if patients_ontime == []:
                        break
                    # single out the nonfetal patients,
                    nonfetal_patients = [patient for patient in patients_ontime if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    # max_waiting_patient = max(patients_ontime, key=lambda x: (self.env.now - x['priority_time']))
                    max_waiting_patient = max(patients_ontime, key=lambda x: (self.env.now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (self.env.now - x['Schedule time']))
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if there is available fetal room and available sonographer
                        if room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice([sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_ontime.remove(max_waiting_patient)
                            room_fetal_available.remove(room)
                            sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            sonographer_available.remove(sonographer)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients,
                                                          key=lambda x: (self.env.now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (
                                                                      self.env.now - x['Schedule time']))
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_ontime.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                room_available.remove(room)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            sonographer_available.remove(sonographer)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            nonfetal_patients.remove(max_waiting_patient)
                            patients_ontime.remove(max_waiting_patient)
                            self._start_exam(sonographer_num, room_num, patient_num)
                        else:
                            break

            # Then deal with late waiting patients
            if patients_late != []:
                while True:
                    if patients_late == []:
                        break
                    # single out the nonfetal patients
                    nonfetal_patients = [patient for patient in patients_late if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_late, key=lambda x: self.env.now - x['priority_time'])
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if there is available fetal room and available sonographer
                        if room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice([sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_late.remove(max_waiting_patient)
                            room_fetal_available.remove(room)
                            sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            sonographer_available.remove(sonographer)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients,
                                                                   key=lambda x: self.env.now - x['priority_time'])
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_late.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                room_available.remove(room)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            sonographer_available.remove(sonographer)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            nonfetal_patients.remove(max_waiting_patient)
                            patients_late.remove(max_waiting_patient)
                            self._start_exam(sonographer_num, room_num, patient_num)
                        else:
                            break
            for patient in patients_early:
                if patient['reservation'] != [] or patient['status'] == 'testing':
                    patients_early.remove(patient)
            # deal with ontime waiting patients first
            if patients_early != []:
                while True:
                    if patients_early == []:
                        break
                    # single out the nonfetal patients,
                    nonfetal_patients = [patient for patient in patients_early if patient['fetal'] == 'no']
                    # find the patient has been waiting the longest time
                    max_waiting_patient = max(patients_early, key=lambda x: (self.env.now - x['Schedule time']))
                    # if the patient has been waiting the longest time is fetal
                    if max_waiting_patient['fetal'] == 'yes':
                        # if there is available fetal room and available sonographer
                        if room_fetal_available != [] and sonographer_fetal_available != []:
                            # get an available sonographer and room
                            sonographer = self._choice([sonographer for sonographer in sonographer_fetal_available])
                            sonographer_num = sonographer['sonographer number']
                            room = self._choice([room for room in room_fetal_available])
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            self._start_exam(sonographer_num, room_num, patient_num)
                            patients_early.remove(max_waiting_patient)
                            room_fetal_available.remove(room)
                            sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            sonographer_available.remove(sonographer)
                        elif nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                            while nonfetal_patients != [] and room_available != [] and sonographer_available != []:
                                # find the nonfetal patient has been waiting the longest time
                                max_waiting_nonfetal_patient = max(nonfetal_patients,
                                                                   key=lambda x: (self.env.now - x['Schedule time']))
                                nonfetal_room_available = []
                                nonfetal_sonographer_available = []
                                for room in room_available:
                                    if room['fetal'] == 'no':
                                        nonfetal_room_available.append(room)
                                for sonographer in sonographer_available:
                                    if sonographer['fetal'] == 'no':
                                        nonfetal_sonographer_available.append(sonographer)
                                if nonfetal_room_available != []:
                                    room = self._choice([room for room in nonfetal_room_available])
                                else:
                                    room = self._choice([room for room in room_available])
                                if nonfetal_sonographer_available != []:
                                    sonographer = self._choice(
                                        [sonographer for sonographer in nonfetal_sonographer_available])
                                else:
                                    sonographer = self._choice([sonographer for sonographer in sonographer_available])
                                sonographer_num = sonographer['sonographer number']
                                room_num = room['room number']
                                patient_num = max_waiting_nonfetal_patient['patient number']
                                max_waiting_nonfetal_patient['status'] = 'testing'
                                self.state['sonographers'][sonographer_num]['status'] = 'working'
                                self.state['rooms'][room_num]['status'] = 'working'
                                nonfetal_patients.remove(max_waiting_nonfetal_patient)
                                patients_early.remove(max_waiting_nonfetal_patient)
                                sonographer_available.remove(sonographer)
                                if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                    sonographer_fetal_available.remove(sonographer)
                                room_available.remove(room)
                                if room['fetal'] in ['yes', 'yes (reserved)']:
                                    room_fetal_available.remove(room)
                                self._start_exam(sonographer_num, room_num, patient_num)
                            break
                        else:
                            break
                    elif max_waiting_patient['fetal'] == 'no':
                        if room_available != [] and sonographer_available != []:
                            nonfetal_room_available = []
                            nonfetal_sonographer_available = []
                            for room in room_available:
                                if room['fetal'] == 'no':
                                    nonfetal_room_available.append(room)
                            for sonographer in sonographer_available:
                                if sonographer['fetal'] == 'no':
                                    nonfetal_sonographer_available.append(sonographer)
                            if nonfetal_room_available != []:
                                room = self._choice([room for room in nonfetal_room_available])
                            else:
                                room = self._choice([room for room in room_available])
                            if nonfetal_sonographer_available != []:
                                sonographer = self._choice(
                                    [sonographer for sonographer in nonfetal_sonographer_available])
                            else:
                                sonographer = self._choice([sonographer for sonographer in sonographer_available])
                            sonographer_num = sonographer['sonographer number']
                            room_num = room['room number']
                            patient_num = max_waiting_patient['patient number']
                            max_waiting_patient['status'] = 'testing'
                            self.state['sonographers'][sonographer_num]['status'] = 'working'
                            self.state['rooms'][room_num]['status'] = 'working'
                            sonographer_available.remove(sonographer)
                            if sonographer['fetal'] in ['yes', 'yes (reserved)']:
                                sonographer_fetal_available.remove(sonographer)
                            room_available.remove(room)
                            if room['fetal'] in ['yes', 'yes (reserved)']:
                                room_fetal_available.remove(room)
                            nonfetal_patients.remove(max_waiting_patient)
                            patients_early.remove(max_waiting_patient)
                            self._start_exam(sonographer_num, room_num, patient_num)
                        else:
                            break



        state_patients_after = [
            self._ontime_waiting_fetal_patients(),
            self._late_waiting_fetal_patients(),
            self._early_waiting_fetal_patients(),
            self._ontime_waiting_nonfetal_patients(),
            self._late_waiting_nonfetal_patients(),
            self._early_waiting_nonfetal_patients()
            ]
        action = [before - after for before, after in zip(state_patients_before, state_patients_after)]
        return action




    def _make_reservations(self, fetal_reservation_ratio, nonfetal_reservation_ratio):
        # define a function to make reservations
        # calculate the number of echo resources in the system
        num_fetal_room = 0
        num_nonfetal_room = 0
        num_both_sonographer = 0
        num_nonfetal_sonographer = 0
        for room in self.state['rooms']:
            if room['fetal'] in ['yes', 'yes (reserved)']:
                num_fetal_room += 1
        for room in self.state['rooms']:
            if room['fetal'] == 'no':
                num_nonfetal_room += 1
        for sonographer in self.state['sonographers']:
            if sonographer['fetal'] in ['yes', 'yes (reserved)'] and sonographer['status'] != 'leave':
                num_both_sonographer += 1
        for sonographer in self.state['sonographers']:
            if sonographer['fetal'] == 'no' and sonographer['status'] != 'leave':
                num_nonfetal_sonographer += 1
        # number of pairs the fetal and non-fetal resources can make
        num_fetal_pair = 0
        num_nonfetal_pair = 0
        if num_fetal_room < num_both_sonographer:
            num_fetal_pair = num_fetal_room
            num_nonfetal_pair = min(num_both_sonographer - num_fetal_room + num_nonfetal_sonographer,
                                    num_nonfetal_room)
        else:
            num_fetal_pair = num_both_sonographer
            num_nonfetal_pair = min(num_fetal_room - num_both_sonographer + num_nonfetal_room,
                                    num_nonfetal_sonographer)
        # change the number of reservations
        num_reserved_fetal_pair = int(num_fetal_pair * fetal_reservation_ratio)
        num_reserved_nonfetal_pair = math.ceil(num_nonfetal_pair * nonfetal_reservation_ratio)
        reserved_room = []
        reserved_sonographer = []
        for i in range(num_fetal_pair):
            for room in self.state['rooms']:
                if (room['fetal'] in ['yes', 'yes (reserved)']) and (room not in reserved_room) and (
                        len(reserved_room) < num_fetal_pair):
                    reserved_room.append(room)
                    self.unreserved_room.remove(room)
                    for sonographer in self.state['sonographers']:
                        if (sonographer['fetal'] in ['yes', 'yes (reserved)']) and (
                                sonographer not in reserved_sonographer) and (sonographer['status'] != 'leave'):
                            reserved_sonographer.append(sonographer)
                            self.unreserved_sonographer.remove(sonographer)
                            self.reserved_fetal_pair.append(
                                [room['room number'], sonographer['sonographer number']])
                            break
        for i in range(num_reserved_nonfetal_pair):
            for room in self.state['rooms']:
                if (room not in reserved_room) and (
                        len(reserved_room) < num_fetal_pair + num_reserved_nonfetal_pair):
                    reserved_room.append(room)
                    self.unreserved_room.remove(room)
                    for sonographer in self.state['sonographers']:
                        if (sonographer not in reserved_sonographer) and (sonographer['status'] != 'leave'):
                            reserved_sonographer.append(sonographer)
                            self.unreserved_sonographer.remove(sonographer)
                            self.reserved_nonfetal_pair.append(
                                [room['room number'], sonographer['sonographer number']])
                            break
        while len(self.reserved_fetal_pair) > num_reserved_fetal_pair:
            self.unreserved_room.append(
                self.state['rooms'][self.reserved_fetal_pair[len(self.reserved_fetal_pair) - 1][0]])
            self.unreserved_sonographer.append(
                self.state['sonographers'][self.reserved_fetal_pair[len(self.reserved_fetal_pair) - 1][1]])
            self.reserved_fetal_pair.remove(self.reserved_fetal_pair[len(self.reserved_fetal_pair) - 1])
        # keep the unreserved lists in state order so that, under common random numbers, a random pick
        # indexes the same resource as in Policies 1/2 (P5(0,0) == P1 and P6(0,0) == P2 day by day)
        self.unreserved_room.sort(key=lambda r: r['room number'])
        self.unreserved_sonographer.sort(key=lambda s: s['sonographer number'])
        fetal_patients = []
        nonfetal_patients = []
        for patient in self.state['patients']:
            if patient['fetal'] == 'yes':
                fetal_patients.append(patient)
            if patient['fetal'] == 'no':
                nonfetal_patients.append(patient)
        reserved_fetal_patients = fetal_patients.copy()[0:num_reserved_fetal_pair]
        reserved_nonfetal_patients = nonfetal_patients.copy()[0:num_reserved_nonfetal_pair]
        compared_index = 0
        if len(reserved_fetal_patients) != 0:
            for i in range(num_reserved_fetal_pair, len(fetal_patients)):
                if fetal_patients[i]['Schedule time'] - reserved_fetal_patients[compared_index][
                    'Schedule time'] >= self.cfg['reservation_spacing']:
                    reserved_fetal_patients.append(fetal_patients[i])
                    compared_index += 1

        compared_index = 0
        if len(reserved_nonfetal_patients) != 0:
            for i in range(num_reserved_nonfetal_pair, len(nonfetal_patients)):
                if nonfetal_patients[i]['Schedule time'] - reserved_nonfetal_patients[compared_index][
                    'Schedule time'] >= self.cfg['reservation_spacing']:
                    reserved_nonfetal_patients.append(nonfetal_patients[i])
                    compared_index += 1

        i = 0
        if num_reserved_fetal_pair != 0:
            for patient in reserved_fetal_patients:
                index = i % num_reserved_fetal_pair
                patient['reservation'] = self.reserved_fetal_pair[index]
                i += 1
        i = 0
        if num_reserved_nonfetal_pair != 0:
            for patient in reserved_nonfetal_patients:
                index = i % num_reserved_nonfetal_pair
                patient['reservation'] = self.reserved_nonfetal_pair[index]
                i += 1

