# COMP 1012 SECTION A03
# ASSIGNMENT: A4 Question 1
# INSTRUCTOR: Josh Hernandez
# Author: Jaskaran Singh
# Version: 2025-12-10
# Purpose: analyzes hospitalization data to extract insights

import numpy as np
import core_lib
TARGET_DISEASE = "mus006"


class Hospitalization:
    def __init__(self, age: int, year: int,severity: int,sex: str):
        self.age = age
        self.year = year
        self.severity = severity
        self.sex=sex
        self.codes = []
    def add_code(self, code: str):
        self.codes.append(code)
    def __str__(self):
        return ("Age: " + str(self.age) + "\nYear: " + str(self.year) 
                + "\nSex: "+ self.sex + "\nSeverity: " + str(self.severity) + "\nCode(s): " + str(self.codes))

class HospGroup:
    def __init__(self, data:np.ndarray):
        self.data=data
        self.codes = core_lib.get_mapping_dict('mapping.txt')
        self.ages = data[:, 0]
        self.severities = data[:, 3]
        self.male_count=np.sum(data[:,1]=='M')
        self.female_count=np.sum(data[:,1]=='F')
        self.hosp_list=self.gen_hospitalizations(data)
    
    def gen_hospitalizations(self, data: np.ndarray) -> dict:
        hospitalization_dict = {}

        for row in data:
            age = int(row[0])
            sex = row[1]
            year = int(row[2])
            severity = int(row[3])
            code = row[4]

            #  Hospitalization object
            hosp = Hospitalization(age, year, severity, sex)
            hosp.add_code(code)
            # Insert into dict
            if year not in hospitalization_dict:
                hospitalization_dict[year] = []
            else:
                hospitalization_dict[year].append(hosp)

        return hospitalization_dict

    # Static method to describe severity
    def severity_description(severity):
        severity_names = {
            1: "Mild",
            2: "Moderate",
            3: "major",
            4: "extreme"
        }
        return severity_names[severity]
    # Getters Method to describe code
    def code_description(self,code_name) -> str:
        return self.codes[code_name]

    def get_hosp_by_year(self, year: int):
        return self.hosp_list[year]

    def get_code_map(self):
        return self.codes

    def get_severity(self):
        return self.severities

    def get_males_sum(self):
        return self.male_count

    def get_females_sum(self):
        return self.female_count
    # Percentage Methods
    def get_male_percentage(self):
        total=self.male_count+self.female_count
        return (self.male_count)/total*100
    
    def get_female_percentage(self):
        total=self.male_count+self.female_count
        return (self.female_count)/total*100
    # first hospitalization details
    def get_first_hosp_list(self):
        first_year = min(self.hosp_list.keys())
        return self.hosp_list[first_year][0]
    
    # major severity percentage
    def get_major_severity(self):
        return np.sum((self.severities==3) & (self.severities==3))/self.severities.shape[0]*100
    
    # smallest age with extreme severity
    def get_smallest_age_with_extreme_severity(self):
        extreme_ages = self.data[self.data[:, 3] == 4]
        return np.min(extreme_ages[:,0])

''' Function to gather experimental and control groups 
from the data based on TARGET_DISEASE '''                
def gather_groups(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target_disease=data[data[:,4]==TARGET_DISEASE]
    nontarget_disease=data[data[:,4]!=TARGET_DISEASE]

    # Create experimental subgroups
    exp_child=target_disease[target_disease[:,0]<16]
    exp_youth=target_disease[(target_disease[:,0]>=16) & (target_disease[:,0]<24)]
    exp_adult=target_disease[(target_disease[:,0]>=24)]
    exp_male=target_disease[target_disease[:,1]=='M']
    exp_female=target_disease[target_disease[:,1]=='F']
    
    # Create control subgroups
    control_child_mask=(data[:,0]<16) & (data[:,4]!=TARGET_DISEASE)
    control_youth_mask=(data[:,0]>=16) & (data[:,0]<24)& (data[:,4]!=TARGET_DISEASE)
    control_adult_mask=(data[:,0]>=24)& (data[:,4]!=TARGET_DISEASE)
    control_male_mask=(data[:,1]=='M')& (data[:,4]!=TARGET_DISEASE)
    control_female_mask=(data[:,1]=='F')& (data[:,4]!=TARGET_DISEASE)

    # Sample control groups to match experimental group sizes as 1:3 ratio
    control_child=core_lib.sample_np_arr(control_child_mask,exp_child.shape[0]*3)
    control_youth=core_lib.sample_np_arr(control_youth_mask,exp_youth.shape[0]*3)
    control_adult=core_lib.sample_np_arr(control_adult_mask,exp_adult.shape[0]*3)
    control_male=core_lib.sample_np_arr(control_male_mask,exp_male.shape[0]*3)
    control_female=core_lib.sample_np_arr(control_female_mask,exp_female.shape[0]*3)
   
    
    ctr_child=data[control_child]
    ctr_youth=data[control_youth]
    ctr_adult=data[control_adult]
    ctr_male=data[control_male]
    ctr_female=data[control_female]

    # Combine all control groups into one array
    total_rows = ctr_child.shape[0] +ctr_youth.shape[0] +ctr_adult.shape[0] +ctr_male.shape[0] +ctr_female.shape[0]
    control_group = np.zeros((total_rows, data.shape[1]), dtype=data.dtype)

    end1 = ctr_child.shape[0]
    control_group[0:end1] = ctr_child

    end2 = end1 + ctr_youth.shape[0]
    control_group[end1:end2] = ctr_youth

    end3 = end2 + ctr_adult.shape[0]
    control_group[end2:end3] = ctr_adult

    end4 = end3 + ctr_male.shape[0]
    control_group[end3:end4] = ctr_male

    end5 = end4 + ctr_female.shape[0]
    control_group[end4:end5] = ctr_female
    return target_disease,control_group

# Function to create HospGroup objects for experimental and control groups
def hospgroups(exp_group, control_group):
    exp = HospGroup(exp_group)
    control = HospGroup(control_group)
    return(exp, control)

# Function to display statistics for a HospGroup
def show_stats(group:HospGroup,group_name):
    print("The chosen code is: {} / {} ".format(TARGET_DISEASE,group.code_description(TARGET_DISEASE)))
    print("{} Insights:".format(group_name))
    print("total hospitalizations: {}".format(group.data.shape[0]))
    print("median age: {}".format(np.median(group.ages)))
    print("male: {}".format(group.get_male_percentage()))
    print("female: {}".format(group.get_female_percentage()))
    print("major severity hospitalizations: {}".format(group.get_major_severity()))
    print("Smallest age with extreme severity {}".format(group.get_smallest_age_with_extreme_severity()))
    print("First Hospitalization Details:\n{}".format(group.get_first_hosp_list()))

# Function to call show stat to display insights for both experimental and control groups
def insights(experimental : HospGroup, controls : HospGroup):
    show_stats(experimental,"Experimental Group")
    print("\n")
    show_stats(controls,"Control Group")

def main ():
    data=core_lib.get_file_as_array("data.csv")
    mapping=core_lib.get_mapping_dict("mapping.txt")
    # Gather experimental and control groups
    (experimental_group,control_group)=gather_groups(data[1])
    # HospGroup objects
    (exp,cont)=hospgroups(experimental_group,control_group)
    insights(exp,cont)

if __name__ == "__main__":
    main ()