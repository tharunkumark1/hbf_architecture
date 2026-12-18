# Overview

This is an architectur for HBF (High Bandwidth Flash) based accelerator for inference applications. 
The idea is to load LLM Weights on to the HBF and use HBM for KV cache on to the acclerator. 

# Proposal 

Since HBF has high latency , we use prefecting (we leverage static deterministic weight loading pattern of inference for dense LLM), this prefetching hides latency. 


# Technical details

* Let's take ARM based CPU with attached Systolic array attached to CPU over UCIe interface with Unified Memory. 
* The systolic array control is exposed as PCIe , where as data is moved from Memory (KV Cache) over UCIe Interface. This approach makes software changes minimal at achiving higher data rate and aviding copy of the data as we use Unified Memory. 
* We will also add SMMU for ATS so that translation overhead will be less. 
* We load Weights in HBF and inference serving runtime will prefetch HBF weight load such a way that this will hide latenchy of HBF loading. 
* Our Systolic array will be one big systolic array (targeted for FFN) and 4 small systlica arrays (targeted for Attention) - Exact sizes in the power of 2 you need to determine based on the following exepcted outcome

# Expected outcome. 

* GIve detailed HW architecture with HW/SW breakdown of this concept in to clean Architecture document in .tex file with respective Architecure diagram. Assume Sandisk HBF for HBF and Micron HBM4 for our architecute . 
* GIve archtiecture numbers and size of Systolic array for our architecture assuming we are targeting LLAMA 405B with given systlic array configuration (1 big systolic array (for FFN) and 4 small systolic array (for Attention))
* Assume we are using MXFP4 for weights and FP8 for KV Cache.


