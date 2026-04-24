configfile: "config.yaml"
rule all:
    input:
        config["metrics_file"]



rule preprocess:
    input:
        config["raw_data"]
    output:
        config["processed_data"]
    log:
        "logs/preprocess.log"
    shell:
        """
        python scripts/preprocess.py {input} {output} > {log} 2>&1
        """

rule train_model:
    input:
        config["processed_data"]
    output:
        config["model_file"]
    params:
        test_size=config["test_size"],
        random_state=config["random_state"]
    log:
        "logs/train_model.log"
    shell:
        """
        python scripts/train_model.py {input} {output} {params.test_size} {params.random_state} > {log} 2>&1
        """

rule evaluate_model:
    input:
        config["model_file"]
    output:
        config["metrics_file"]
    log:
        "logs/evaluate_model.log"
    shell:
        """
        python scripts/evaluate_model.py {input} {output} > {log} 2>&1
        """


