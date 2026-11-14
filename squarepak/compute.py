def device_info(backend:str='auto')->dict:
    '''

    :param backend:
    :return:
    '''
    result={'requested':backend,'selected':'cpu','cuda_available':False,'gpu_name':None}
    if backend=='cpu': return result
    try:
        import torch
        result['cuda_available']=torch.cuda.is_available()
        if torch.cuda.is_available():
            result['gpu_name']=torch.cuda.get_device_name(0)
            result['selected']='cuda'
    except ImportError:
        if backend=='cuda': raise RuntimeError('PyTorch is not installed; install CUDA-enabled PyTorch')
    if backend=='cuda' and not result['cuda_available']:
        raise RuntimeError('CUDA requested but unavailable')
    return result
